FROM python:3.12.16-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30
# CPU-only torch wheels: avoids pulling multi-GB CUDA libs. Versions as resolved for image 0.4.
RUN pip install --no-cache-dir torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy==2.5.4 onnx==1.23.2 onnxruntime==1.31.1 boto3==1.43.123 pika==1.4.4 kubernetes==37.0.1 mlflow-skinny==3.17.2
# mlflow-skinny == MLFLOW_VERSION of the server (versions.env); this layer is unchanged since image 0.7 (X1/X2 pull levels).
RUN pip install --no-cache-dir prometheus-client==0.26.0
# Bake ImageNet weights into the image -> no internet access needed at job runtime
ENV TORCH_HOME=/opt/torch
RUN python -c "from torchvision.models import resnet50, ResNet50_Weights as W; resnet50(weights=W.IMAGENET1K_V2)"
WORKDIR /app
COPY train.py compare_and_deploy.py registry.py telemetry.py cgroup.py ./
ENTRYPOINT ["python", "train.py"]
