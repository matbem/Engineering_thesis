FROM python:3.12-slim
# CPU-only torch wheels: avoids pulling multi-GB CUDA libs. Pin versions for reproducibility.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy onnx onnxruntime boto3 pika kubernetes mlflow-skinny
# Bake ImageNet weights into the image -> no internet access needed at job runtime
ENV TORCH_HOME=/opt/torch
RUN python -c "from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights as W; mobilenet_v3_small(weights=W.IMAGENET1K_V1)"
WORKDIR /app
COPY train.py compare_and_deploy.py ./
ENTRYPOINT ["python", "train.py"]
