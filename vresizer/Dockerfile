# Build context: vresizer/ (scripts/dev-env.sh sends only the files it copies).
FROM python:3.12.16-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30
RUN pip install --no-cache-dir fastapi==0.142.2 uvicorn==0.54.0 kubernetes==37.0.1 prometheus-client==0.26.0
WORKDIR /app
COPY app.py ./
ENTRYPOINT ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
