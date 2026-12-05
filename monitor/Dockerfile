# Build context: the repo root (scripts/dev-env.sh sends only monitor/, compare_and_deploy.py and registry.py).
FROM python:3.12.16-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30
RUN pip install --no-cache-dir fastapi==0.142.2 uvicorn==0.54.0 boto3==1.43.123 numpy==2.5.4 pika==1.4.4 \
    kubernetes==37.0.1 prometheus-client==0.26.0 mlflow-skinny==3.17.2
# mlflow-skinny == MLFLOW_VERSION of the server (versions.env)
WORKDIR /app
COPY monitor/app.py training/compare_and_deploy.py training/registry.py ./
ENTRYPOINT ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
