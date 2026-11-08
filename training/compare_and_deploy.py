"""Model lineage state + InferenceService patches. Used by the trainer (deploy) and the monitor (decide).

State lives in s3://<bucket>/<prefix>/: champion.json, candidate.json, history.jsonl. It is the only
source of truth for which model is the champion: after a rollback spec.storageUri still names the
rejected model (docs/spikes.md, 0.2).
"""
import json
import os
import time

from kubernetes import client, config
from kubernetes.client.exceptions import ApiException

NS = os.getenv("ISVC_NAMESPACE", "models")
NAME = os.getenv("ISVC_NAME", "eurosat")
RUNTIME = os.getenv("ISVC_RUNTIME", "onnx-lite")
CANARY_PERCENT = int(os.getenv("CANARY_PERCENT", "10"))
GVP = dict(group="serving.kserve.io", version="v1beta1", namespace=NS, plural="inferenceservices")
# Campaign settings (docs/plan-campaign.md §2). Defaults = versions.env KNATIVE_TARGET / KNATIVE_WINDOW /
# PREDICTOR_MAX_REPLICAS (tests/test_compare_and_deploy.py checks they agree); the env vars only override.
KNATIVE_TARGET = os.getenv("KNATIVE_TARGET", "1")  # default 100 at 70%: one CPU pod (~1 req/s) would never scale out
KNATIVE_WINDOW = os.getenv("KNATIVE_WINDOW", "6s")  # stable window; shortens the wait-for-zero from ~90 s to ~36 s
MAX_REPLICAS = int(os.getenv("PREDICTOR_MAX_REPLICAS", "3"))
ANNOTATIONS = {
    "serving.kserve.io/enable-tag-routing": "true",  # prev-/latest- URLs for the paired shadow evaluation
    "autoscaling.knative.dev/target-burst-capacity": "-1",  # activator always in path (docs/spikes.md, 0.3)
    "autoscaling.knative.dev/target": KNATIVE_TARGET,
    "autoscaling.knative.dev/window": KNATIVE_WINDOW,
}


def _read_json(s3, bucket, key):
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except s3.exceptions.NoSuchKey:
        return None


def read_champion(s3, bucket, prefix):
    return _read_json(s3, bucket, f"{prefix}/champion.json")


def read_candidate(s3, bucket, prefix):
    return _read_json(s3, bucket, f"{prefix}/candidate.json")


def write_champion(s3, bucket, prefix, model):
    s3.put_object(Bucket=bucket, Key=f"{prefix}/champion.json", Body=json.dumps(model).encode())


def write_candidate(s3, bucket, prefix, model):
    s3.put_object(Bucket=bucket, Key=f"{prefix}/candidate.json", Body=json.dumps(model).encode())


def clear_candidate(s3, bucket, prefix):
    s3.delete_object(Bucket=bucket, Key=f"{prefix}/candidate.json")


def append_history(s3, bucket, prefix, event, **fields):
    key = f"{prefix}/history.jsonl"
    try:
        old = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except s3.exceptions.NoSuchKey:
        old = b""
    line = json.dumps({"event": event, "t": round(time.time(), 3), **fields}).encode() + b"\n"
    s3.put_object(Bucket=bucket, Key=key, Body=old + line)  # one writer at a time: maxReplicaCount 1, one monitor


def isvc_manifest(uri):
    return {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {"name": NAME, "namespace": NS, "annotations": ANNOTATIONS},
        "spec": {"predictor": {
            "minReplicas": 0,  # KServe default is 1 -> no scale-to-zero without this
            "maxReplicas": MAX_REPLICAS,
            "serviceAccountName": "kserve-minio",
            "model": {
                "modelFormat": {"name": "onnx-lite"},
                "runtime": RUNTIME,
                "storageUri": uri,
                "resources": {"requests": {"cpu": "500m", "memory": "512Mi"},
                              "limits": {"cpu": "1", "memory": "1Gi"}},
            },
        }},
    }


def _api():
    config.load_incluster_config()
    return client.CustomObjectsApi()


def _patch(api, canary, uri=None):
    """canary None removes canaryTrafficPercent (merge patch): the latest revision gets 100%."""
    body = {"metadata": {"annotations": ANNOTATIONS}, "spec": {"predictor": {"canaryTrafficPercent": canary}}}
    if uri:  # changing storageUri -> new Knative revision; storage-initializer pulls new model.onnx
        body["spec"]["predictor"]["model"] = {"storageUri": uri}
    api.patch_namespaced_custom_object(name=NAME, body=body, **GVP)


def deploy_canary(s3, bucket, prefix, cand):
    """Returns "bootstrap" (first model, 100% of traffic) or "canary" (candidate.json written)."""
    api = _api()
    champ = read_champion(s3, bucket, prefix)
    try:
        if champ is None:
            _patch(api, None, cand["uri"])
        else:
            _patch(api, CANARY_PERCENT, cand["uri"])
    except ApiException as e:
        if e.status != 404:
            raise
        api.create_namespaced_custom_object(body=isvc_manifest(cand["uri"]), **GVP)
        champ = None
    role = "canary" if champ else "bootstrap"
    # Deploy first: the state files only change if the patch succeeded.
    if champ:
        write_candidate(s3, bucket, prefix, cand)
    else:
        write_champion(s3, bucket, prefix, cand)
    append_history(s3, bucket, prefix, role, block=cand["block"], uri=cand["uri"])
    print(f"{role}: {NS}/{NAME} -> {cand['uri']}", flush=True)
    return role


def promote(s3, bucket, prefix, cand, **decision):
    _patch(_api(), None)
    write_champion(s3, bucket, prefix, cand)
    clear_candidate(s3, bucket, prefix)
    append_history(s3, bucket, prefix, "promote", block=cand["block"], uri=cand["uri"], **decision)


def rollback(s3, bucket, prefix, cand, **decision):
    """canaryTrafficPercent 0 pins traffic to the champion revision and the next candidate splits
    against the champion, not the rejected model; no cold start of its own (docs/spikes.md, 0.2)."""
    _patch(_api(), 0)
    clear_candidate(s3, bucket, prefix)
    append_history(s3, bucket, prefix, "rollback", block=cand["block"], uri=cand["uri"], **decision)


def predictor_status():
    isvc = _api().get_namespaced_custom_object(name=NAME, **GVP)
    return isvc.get("status", {}).get("components", {}).get("predictor", {})


def tag_urls(status=None):
    """{"champion": url} plus "candidate" once both tags exist. A leftover "latest" tag at 0% after a
    rollback also shows up here: only candidate.json says whether a candidate is really pending."""
    status = status if status is not None else predictor_status()
    tags = {t.get("tag"): t["url"] for t in status.get("traffic", []) if t.get("url")}
    if "prev" not in tags:  # no split (e.g. right after a promotion): the prev- host answers 404
        return {"champion": status.get("url")} if status.get("url") else {}
    return {"champion": tags["prev"], "candidate": tags["latest"]}


def candidate_ready(status=None):
    """True once the newest revision is Ready and the split points at it. Both tags are required:
    during a rollout "latest" can already be routed while "prev" is not published yet."""
    status = status if status is not None else predictor_status()
    latest = status.get("latestCreatedRevision")
    tags = {t.get("tag"): t.get("revisionName") for t in status.get("traffic", [])}
    return latest is not None and latest == status.get("latestReadyRevision") and tags.get("latest") == latest \
        and "prev" in tags
