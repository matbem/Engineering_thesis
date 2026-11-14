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

# AWS-style creds consumed by training jobs, MLflow, and the KServe
# storage-initializer. Mirrored into every namespace that pulls from S3.
for ns in "${MINIO_NAMESPACE}" models; do
  ensure_namespace "${ns}"
  k create secret generic minio-creds -n "${ns}" \
    --from-literal=AWS_ACCESS_KEY_ID="${MINIO_ROOT_USER}" \
    --from-literal=AWS_SECRET_ACCESS_KEY="${MINIO_PW}" \
    --from-literal=MLFLOW_S3_ENDPOINT_URL="http://minio.${MINIO_NAMESPACE}.svc.cluster.local:9000" \
    --from-literal=S3_ENDPOINT="minio.${MINIO_NAMESPACE}.svc.cluster.local:9000" \
    --from-literal=S3_USE_HTTPS=0 \
    --from-literal=S3_VERIFY_SSL=0 \
    --dry-run=client -o yaml | k apply -f - >/dev/null
done
log_ok "minio-creds secret present in: ${MINIO_NAMESPACE}, models"

k get pods,pvc -n "${MINIO_NAMESPACE}"
log "browse buckets with: cluster/mc.sh ls -r local/"
