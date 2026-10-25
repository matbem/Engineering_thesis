"""Incremental fine-tuning job: MobileNetV3-Small on EuroSAT.

One Job = one data block:
  1. consume one MinIO "object created" event from RabbitMQ (-> block key)
  2. load the current champion (or ImageNet weights for the first block)
  3. fine-tune on the NEW block only
  4. export ONNX (preprocessing baked in), evaluate it on the fixed test set
  5. upload candidate, hand over to compare_and_deploy
"""
import io
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

import boto3
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from botocore.config import Config
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

import compare_and_deploy

DATA_BUCKET = os.getenv("DATA_BUCKET", "datasets")
MODEL_BUCKET = os.getenv("MODEL_BUCKET", "models")
TEST_KEY = os.getenv("TEST_KEY", "eurosat/test.npz")
MODEL_PREFIX = os.getenv("MODEL_PREFIX", "eurosat")
QUEUE = os.getenv("QUEUE", "eurosat-blocks")
NUM_CLASSES = 10
IMG_SIZE = int(os.getenv("IMG_SIZE", "128"))  # 64 native; upsampled for the ImageNet backbone
EPOCHS = int(os.getenv("EPOCHS", "3"))
BATCH = int(os.getenv("BATCH_SIZE", "64"))
LR = float(os.getenv("LR", "1e-3"))
FREEZE_BACKBONE = os.getenv("FREEZE_BACKBONE", "1") == "1"

torch.manual_seed(int(os.getenv("SEED", "0")))
torch.set_num_threads(int(os.getenv("TORCH_THREADS", "2")))  # match the pod CPU limit

s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"],
                  config=Config(s3={"addressing_style": "path"}))


class EuroSATNet(nn.Module):
    """Takes raw (N, 64, 64, 3) float pixels 0-255; resize + normalisation live in the graph,
    so the exported ONNX needs no client-side preprocessing."""

    def __init__(self, pretrained: bool):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = mobilenet_v3_small(weights=weights)
        self.net.classifier[3] = nn.Linear(self.net.classifier[3].in_features, NUM_CLASSES)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2) / 255.0
        x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std)


def next_block_key() -> str:
    if os.getenv("BLOCK_KEY"):  # manual run / debugging
        return os.environ["BLOCK_KEY"]
    import pika
    conn = pika.BlockingConnection(pika.URLParameters(os.environ["AMQP_URL"]))
    method, _, body = conn.channel().basic_get(QUEUE, auto_ack=True)
    conn.close()
    if method is None:  # another job already took the message
        print("queue empty, nothing to do")
        sys.exit(0)
    rec = json.loads(body)["Records"][0]["s3"]
    return urllib.parse.unquote_plus(rec["object"]["key"])


def load_npz(bucket, key):
    d = np.load(io.BytesIO(s3.get_object(Bucket=bucket, Key=key)["Body"].read()))
    return d["x"], d["y"]


def train(model, x, y):
    if FREEZE_BACKBONE:
        for p in model.net.features.parameters():
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    X, Y = torch.from_numpy(x).float(), torch.from_numpy(y).long()
    for epoch in range(EPOCHS):
        model.train()
        if FREEZE_BACKBONE:
            model.net.features.eval()  # frozen weights alone don't stop BatchNorm stat drift
        perm, total = torch.randperm(len(X)), 0.0
        for i in range(0, len(X), BATCH):
            idx = perm[i:i + BATCH]
            xb = X[idx]
            if torch.rand(1) < 0.5:
                xb = xb.flip(1)  # vertical flip (NHWC)
            if torch.rand(1) < 0.5:
                xb = xb.flip(2)  # horizontal flip
            loss = F.cross_entropy(model(xb), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch}: loss {total / len(X):.4f}", flush=True)


def export_onnx(model, path):
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 64, 64, 3), str(path),
                      input_names=["images"], output_names=["logits"],
                      dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)


def evaluate(path, x, y) -> float:
    """Evaluates the exported ONNX file, i.e. exactly the artifact KServe will serve."""
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    preds = np.concatenate([
        sess.run(None, {"images": x[i:i + 256].astype(np.float32)})[0].argmax(1)
        for i in range(0, len(x), 256)])
    return float((preds == y).mean())


def log_mlflow(c):
    if not os.getenv("MLFLOW_TRACKING_URI"):
        return
    import mlflow
    try:  # tracking is best-effort: an MLflow outage must never block promotion
        mlflow.set_experiment("eurosat-incremental")
        with mlflow.start_run(run_name=c["block"]):
            mlflow.log_params({"block": c["block"], "parent": c["parent"], "n_train": c["n_train"],
                               "img_size": IMG_SIZE, "epochs": EPOCHS, "lr": LR,
                               "freeze_backbone": FREEZE_BACKBONE})
            mlflow.log_metrics({"test_accuracy": c["accuracy"], "train_seconds": c["train_seconds"]})
    except Exception as e:
        print(f"mlflow logging skipped: {e!r}", flush=True)


def main():
    key = next_block_key()
    block = Path(key).stem
    print(f"block: s3://{DATA_BUCKET}/{key}", flush=True)
    x, y = load_npz(DATA_BUCKET, key)
    x_test, y_test = load_npz(DATA_BUCKET, TEST_KEY)

    champion = compare_and_deploy.read_champion(s3, MODEL_BUCKET, MODEL_PREFIX)
    model = EuroSATNet(pretrained=champion is None)
    if champion:
        raw = s3.get_object(Bucket=MODEL_BUCKET, Key=f"{champion['prefix']}/train/state_dict.pt")
        model.load_state_dict(torch.load(io.BytesIO(raw["Body"].read()), map_location="cpu"))

    t0 = time.time()
    train(model, x, y)
    train_s = time.time() - t0

    out = Path("/tmp/model")
    out.mkdir(exist_ok=True)
    export_onnx(model, out / "model.onnx")
    torch.save(model.state_dict(), out / "state_dict.pt")
    acc = evaluate(out / "model.onnx", x_test, y_test)

    # Immutable prefix per candidate; serve/ holds ONLY what storage-initializer should download.
    prefix = f"{MODEL_PREFIX}/candidates/{block}-{int(time.time())}"
    s3.upload_file(str(out / "model.onnx"), MODEL_BUCKET, f"{prefix}/serve/model.onnx")
    s3.upload_file(str(out / "state_dict.pt"), MODEL_BUCKET, f"{prefix}/train/state_dict.pt")
    cand = {"block": block, "prefix": prefix, "uri": f"s3://{MODEL_BUCKET}/{prefix}/serve",
            "accuracy": acc, "train_seconds": round(train_s, 2), "n_train": int(len(y)),
            "parent": champion["uri"] if champion else None}
    s3.put_object(Bucket=MODEL_BUCKET, Key=f"{prefix}/metrics.json", Body=json.dumps(cand).encode())
    print(json.dumps(cand), flush=True)

    log_mlflow(cand)
    compare_and_deploy.main(s3, MODEL_BUCKET, MODEL_PREFIX, cand)


if __name__ == "__main__":
    main()