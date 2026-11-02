"""Promote a candidate if it beats the champion on the fixed test set; point KServe at it."""
import json
import os

from kubernetes import client, config
from kubernetes.client.exceptions import ApiException

NS = os.getenv("ISVC_NAMESPACE", "models")
NAME = os.getenv("ISVC_NAME", "eurosat")
RUNTIME = os.getenv("ISVC_RUNTIME", "onnx-lite")
MARGIN = float(os.getenv("PROMOTE_MARGIN", "0.0"))  # require cand > champ + margin
GVP = dict(group="serving.kserve.io", version="v1beta1", namespace=NS, plural="inferenceservices")


def read_champion(s3, bucket, prefix):
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=f"{prefix}/champion.json")["Body"].read())
    except s3.exceptions.NoSuchKey:
        return None


def isvc_manifest(uri):
    return {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {"name": NAME, "namespace": NS},
        "spec": {"predictor": {
            "minReplicas": 0,  # KServe default is 1 -> no scale-to-zero without this
            "maxReplicas": 3,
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


def deploy(uri):
    config.load_incluster_config()
    api = client.CustomObjectsApi()
    try:  # changing storageUri -> new Knative revision; storage-initializer pulls new model.onnx
        api.patch_namespaced_custom_object(
            name=NAME, body={"spec": {"predictor": {"model": {"storageUri": uri}}}}, **GVP)
        print(f"patched {NS}/{NAME} -> {uri}")
    except ApiException as e:
        if e.status != 404:
            raise
        api.create_namespaced_custom_object(body=isvc_manifest(uri), **GVP)  # first block
        print(f"created {NS}/{NAME} -> {uri}")


def main(s3, bucket, prefix, cand):
    """Returns (promoted, champion the candidate was compared against or None)."""
    champ = read_champion(s3, bucket, prefix)
    if champ is not None and cand["accuracy"] <= champ["accuracy"] + MARGIN:
        print(f"rejected: {cand['accuracy']:.4f} <= champion {champ['accuracy']:.4f} + {MARGIN}")
        return False, champ
    deploy(cand["uri"])  # deploy first: champion.json only changes if the patch succeeded
    s3.put_object(Bucket=bucket, Key=f"{prefix}/champion.json", Body=json.dumps(cand).encode())
    print(f"promoted {cand['block']} (acc {cand['accuracy']:.4f})")
    return True, champ
