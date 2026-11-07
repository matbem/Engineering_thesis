FROM python:3.12.16-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30
# kserve SDK pinned to the cluster's KServe version (v0.20.0); onnxruntime pinned for reproducible cold starts.
RUN pip install --no-cache-dir kserve==0.20.0 onnxruntime==1.31.0 numpy==2.5.4
WORKDIR /app
COPY model.py .
ENTRYPOINT ["python", "model.py"]
