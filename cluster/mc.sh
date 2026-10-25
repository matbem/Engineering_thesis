#!/usr/bin/env bash
# MinIO client against the in-cluster MinIO, without exposing it on the host.
#   cluster/mc.sh ls -r local/mlflow/
#   cluster/mc.sh cp ./block-03.tar local/datasets/
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

[ $# -gt 0 ] || die "usage: cluster/mc.sh <mc args>   e.g. cluster/mc.sh ls -r local/"
require_cluster

PW="$(read_secret "${SECRETS_DIR}/minio-root-password")"
k run "mc-${RANDOM}" --rm -i --restart=Never -n "${MINIO_NAMESPACE}" \
  --image="${MC_IMAGE}" --command -- \
  sh -c "mc alias set local http://minio.${MINIO_NAMESPACE}.svc.cluster.local:9000 '${MINIO_ROOT_USER}' '${PW}' >/dev/null && mc $*"
