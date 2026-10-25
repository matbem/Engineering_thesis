#!/usr/bin/env bash
# Copy MinIO keys from pipeline/minio-creds into models/minio-s3 (run after applying 01-kserve-minio.yaml).
# Merge-patches .data only: keeps the serving.kserve.io/s3-* annotations, unlike `create --dry-run | apply`.
set -euo pipefail
data=$(kubectl -n pipeline get secret minio-creds \
  -o jsonpath='{"{"}"AWS_ACCESS_KEY_ID":"{.data.AWS_ACCESS_KEY_ID}","AWS_SECRET_ACCESS_KEY":"{.data.AWS_SECRET_ACCESS_KEY}"{"}"}')
kubectl -n models patch secret minio-s3 --type merge -p "{\"data\":$data}"
