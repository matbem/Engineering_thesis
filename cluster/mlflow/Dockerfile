# Tag comes from MLFLOW_VERSION in versions.env, passed by cluster/07-mlflow.sh.
# The default only exists so a bare `docker build` still works.
ARG MLFLOW_VERSION=v3.17.2
FROM ghcr.io/mlflow/mlflow:${MLFLOW_VERSION}

# boto3 is not in the upstream image. The server does not proxy artifacts (--no-serve-artifacts), but the
# UI lists and downloads them from s3://mlflow/ with it. Same pin as the trainer and monitor images.
RUN pip install --no-cache-dir boto3==1.43.123

ENTRYPOINT ["mlflow"]
