FROM python:3.12-slim
# CPU-only torch wheels: avoids pulling multi-GB CUDA libs. Pin versions for reproducibility.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy onnx onnxruntime boto3 pika kubernetes mlflow-skinny
# Own layer: adding it above would re-resolve the unpinned torch stack.
RUN pip install --no-cache-dir prometheus-client==0.26.0
# Bake ImageNet weights into the image -> no internet access needed at job runtime
ENV TORCH_HOME=/opt/torch
RUN python -c "from torchvision.models import resnet50, ResNet50_Weights as W; resnet50(weights=W.IMAGENET1K_V2)"
WORKDIR /app
COPY train.py compare_and_deploy.py telemetry.py ./
ENTRYPOINT ["python", "train.py"]
