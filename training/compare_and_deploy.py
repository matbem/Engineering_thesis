"""InferenceService patches + promotion state. Used by the trainer (deploy) and the monitor (decide).

Promotion state lives in the MLflow Model Registry (registry.py): the alias "champion" is the only source of truth
for which model is the champion, "candidate" for the model in canary. Not the ISVC spec: after a rollback
spec.storageUri still names the rejected model (docs/spikes.md, 0.2). Every function patches the ISVC first and
moves an alias only after the patch succeeded.
"""
import os

from kubernetes import client, config
from kubernetes.client.exceptions import ApiException

import registry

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


def deploy_canary(cand):
    """Returns "bootstrap" (first model, 100% of traffic, alias champion) or "canary" (alias candidate)."""
    api = _api()
    champ = registry.read_champion()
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
    # Deploy first: the aliases only move if the patch succeeded.
    if champ:
        registry.set_candidate(cand)
    else:
        registry.set_champion(cand, "bootstrap")
    print(f"{role}: {NS}/{NAME} -> {cand['uri']} ({registry.NAME} v{cand['version']})", flush=True)
    return role


def promote(cand, **decision):
    _patch(_api(), None)
    registry.set_champion(cand, "promoted")
    registry.clear_candidate()
    registry.tag_decision(cand, "promoted", **decision)


def rollback(cand, **decision):
    """canaryTrafficPercent 0 pins traffic to the champion revision and the next candidate splits
    against the champion, not the rejected model; no cold start of its own (docs/spikes.md, 0.2)."""
    _patch(_api(), 0)
    registry.clear_candidate()
    registry.tag_decision(cand, "rejected", **decision)


def predictor_status():
    isvc = _api().get_namespaced_custom_object(name=NAME, **GVP)
    return isvc.get("status", {}).get("components", {}).get("predictor", {})


def tag_urls(status=None):
    """{"champion": url} plus "candidate" once both tags exist. A leftover "latest" tag at 0% after a
    rollback also shows up here: only the candidate alias says whether a candidate is really pending."""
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
