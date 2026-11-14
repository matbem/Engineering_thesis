#!/usr/bin/env bash
# MinIO - S3 API for datasets, MLflow artifacts (runs + registered model versions) and the monitor state.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

banner "06 - MinIO (chart ${MINIO_CHART_VERSION}, ${MINIO_IMAGE_TAG})"
require_cluster
ensure_namespace "${MINIO_NAMESPACE}"

PW_FILE="${SECRETS_DIR}/minio-root-password"
# Generate once; MinIO persists its root creds in the PVC, so regenerating on an
# existing install locks the cluster out of its own object store.
ensure_secret_file "${PW_FILE}" openssl rand -base64 24
MINIO_PW="$(read_secret "${PW_FILE}")"

# buckets[N] is a list value, so it has to be built rather than templated.
bucket_args=()
idx=0
for b in ${MINIO_BUCKETS}; do
  bucket_args+=(--set "buckets[${idx}].name=${b},buckets[${idx}].policy=none")
  idx=$((idx + 1))
done

helm_ repo add minio https://charts.min.io/ --force-update >/dev/null
helm_ repo update minio >/dev/null

helm_ upgrade --install minio minio/minio -n "${MINIO_NAMESPACE}" \
  --version "${MINIO_CHART_VERSION}" \
  --set mode=standalone \
  --set replicas=1 \
  --set "image.tag=${MINIO_IMAGE_TAG}" \
  --set "mcImage.tag=${MC_IMAGE##*:}" \
  --set "persistence.size=${MINIO_STORAGE_SIZE}" \
  --set "rootUser=${MINIO_ROOT_USER}" \
  --set "rootPassword=${MINIO_PW}" \
  --set resources.requests.memory=1Gi \
  "${bucket_args[@]}" \
  --wait --timeout 10m

# AWS-style creds for the trainer, the monitor and MLflow (server UI + clients writing run artifacts to
# s3://mlflow). KServe's storage-initializer uses models/minio-s3 instead (scripts/sync-minio-secret.sh).
# S3_ENDPOINT is set per workload in its manifest.
k create secret generic minio-creds -n "${MINIO_NAMESPACE}" \
  --from-literal=AWS_ACCESS_KEY_ID="${MINIO_ROOT_USER}" \
  --from-literal=AWS_SECRET_ACCESS_KEY="${MINIO_PW}" \
  --from-literal=MLFLOW_S3_ENDPOINT_URL="http://minio.${MINIO_NAMESPACE}.svc.cluster.local:9000" \
  --dry-run=client -o yaml | k apply -f - >/dev/null
log_ok "minio-creds secret present in: ${MINIO_NAMESPACE}"

k get pods,pvc -n "${MINIO_NAMESPACE}"
log "browse buckets with: cluster/mc.sh ls -r local/"
