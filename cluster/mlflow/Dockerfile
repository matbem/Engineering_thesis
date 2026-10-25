# Tag comes from MLFLOW_VERSION in versions.env, passed by cluster/07-mlflow.sh.
# The default only exists so a bare `docker build` still works.
ARG MLFLOW_VERSION=v3.16.1
FROM ghcr.io/mlflow/mlflow:${MLFLOW_VERSION}

# boto3 is not in the upstream image but is required for --serve-artifacts
# against the MinIO S3 endpoint.
RUN pip install --no-cache-dir boto3

ENTRYPOINT ["mlflow"]
