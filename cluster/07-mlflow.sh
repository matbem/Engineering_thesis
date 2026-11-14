#!/usr/bin/env bash
# MLflow tracking server + model registry. Backend store is SQLite on a PVC; artifacts live in the MinIO
# 'mlflow' bucket and clients (trainer, monitor, host scripts) read and write them directly with
# MLFLOW_S3_ENDPOINT_URL + minio-creds (--no-serve-artifacts). The server only needs S3 for the UI.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

banner "07 - MLflow ${MLFLOW_VERSION}"
require_cluster
ensure_namespace "${MINIO_NAMESPACE}"

k get secret minio-creds -n "${MINIO_NAMESPACE}" >/dev/null 2>&1 \
  || die "secret minio-creds missing - run cluster/06-minio.sh first"

IMAGE="${MLFLOW_IMAGE}:${MLFLOW_VERSION}"

# Build straight into minikube's docker daemon - no registry, no push.
log "building ${IMAGE} inside the ${MINIKUBE_PROFILE} docker daemon"
eval "$(minikube -p "${MINIKUBE_PROFILE}" docker-env)"
docker build \
  --build-arg "MLFLOW_VERSION=${MLFLOW_VERSION}" \
  -t "${IMAGE}" \
  "${CLUSTER_DIR}/mlflow/"
eval "$(minikube -p "${MINIKUBE_PROFILE}" docker-env -u)"

# Inject the pinned tag so versions.env stays the only place it is set.
# (both the server and the db-upgrade initContainer)
sed "s|image: ${MLFLOW_IMAGE}:.*|image: ${IMAGE}|" \
  "${MANIFESTS_DIR}/platform/mlflow.yaml" | k apply -f -

wait_rollout "${MINIO_NAMESPACE}" deploy/mlflow 300s
k get deploy mlflow -n "${MINIO_NAMESPACE}" \
  -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}'
log_ok "MLflow ready at http://mlflow.${MINIO_NAMESPACE}.svc.cluster.local:5000"
log    "UI: kubectl --context ${KUBE_CONTEXT} -n ${MINIO_NAMESPACE} port-forward svc/mlflow 5000:5000"
