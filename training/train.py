"""Incremental fine-tuning job: ResNet-50 on EuroSAT.

One message = one Job = one pod = one data block. Every run is cold by design (ScaledJob semantics).
  1. take one retrain message from RabbitMQ, unacked (-> block key)
  2. load the current champion (or ImageNet weights for the first block)
  3. fine-tune on that block only
  4. export ONNX (preprocessing baked in), evaluate it on the static test set (reporting only)
  5. upload the candidate and deploy it as a canary; the monitor decides on promotion
  6. ack: a pod killed before this point gets the block redelivered to the next Job
"""
import time

T_PROCESS_START = time.time()  # before the heavy imports: they are a measured cold-start phase

import io
import json
import os
import threading
import urllib.parse
from pathlib import Path

import boto3
import numpy as np
import onnxruntime as ort
import pika
import torch
import torch.nn as nn
import torch.nn.functional as F
from botocore.config import Config
from torchvision.models import ResNet50_Weights, resnet50

import compare_and_deploy
import telemetry
from cgroup import cpu_quota_cores

T_IMPORTS_DONE = time.time()

DATA_BUCKET = os.getenv("DATA_BUCKET", "datasets")
MODEL_BUCKET = os.getenv("MODEL_BUCKET", "models")
TEST_KEY = os.getenv("TEST_KEY", "eurosat/test.npz")
MODEL_PREFIX = os.getenv("MODEL_PREFIX", "eurosat")
QUEUE = os.getenv("QUEUE", "eurosat-retrain")
NUM_CLASSES = 10
IMG_SIZE = int(os.getenv("IMG_SIZE", "224"))  # 64 native; upsampled for the ImageNet backbone
EPOCHS = int(os.getenv("EPOCHS", "4"))
BATCH = int(os.getenv("BATCH_SIZE", "16"))  # same speed as 32 on CPU, 1.4 GB less peak memory
EVAL_BATCH = 32  # 256 peaks at 5.4 GB on ResNet-50; 32 needs 0.8 GB at the same speed
LR = float(os.getenv("LR", "1e-4"))  # low: the whole pretrained network is fine-tuned
FREEZE_BACKBONE = os.getenv("FREEZE_BACKBONE", "0") == "1"
EVAL_STATIC = os.getenv("EVAL_STATIC", "1") == "1"
# Startup benchmark: stop after N training batches, nothing is evaluated, uploaded or deployed.
BENCH_MAX_STEPS = int(os.getenv("BENCH_MAX_STEPS", "0"))
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT_NAME", "eurosat-resnet50")
# Train and evaluate, but upload, register and deploy nothing: repeated runs leave the lineage and the
# InferenceService untouched (vertical-resize experiment X7).
SKIP_DEPLOY = os.getenv("SKIP_DEPLOY", "0") == "1"
# "auto": threads = whole cores of the cgroup CPU quota, re-read every THREAD_CHECK_EVERY batches so an
# in-place resize (PATCH pods/<p>/resize) is used without a restart. A number: fixed, never re-read (X5).
TORCH_THREADS = os.getenv("TORCH_THREADS", "auto")
AUTO_THREADS = TORCH_THREADS == "auto"
THREAD_CHECK_EVERY = int(os.getenv("THREAD_CHECK_EVERY", "10"))

torch.manual_seed(int(os.getenv("SEED", "0")))
torch.set_num_threads(cpu_quota_cores() if AUTO_THREADS else int(TORCH_THREADS))  # match the pod CPU limit

s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"],
                  config=Config(s3={"addressing_style": "path"}))


class EuroSATNet(nn.Module):
    """Takes raw (N, 64, 64, 3) float pixels 0-255; resize + normalisation live in the graph,
    so the exported ONNX needs no client-side preprocessing."""

    def __init__(self, pretrained: bool):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.net = resnet50(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, NUM_CLASSES)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2) / 255.0
        x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std)


def parse_message(body):
    """Returns (block key, message). Monitor format first, then the old MinIO event format."""
    msg = json.loads(body)
    if "block_key" in msg:
        return msg["block_key"], msg
    return urllib.parse.unquote_plus(msg["Records"][0]["s3"]["object"]["key"]), msg


def load_npz(bucket, key):
    d = np.load(io.BytesIO(s3.get_object(Bucket=bucket, Key=key)["Body"].read()))
    return d["x"], d["y"]


def follow_cpu_quota(step):
    """Matches the intra-op pool to the cgroup quota; a no-op unless the quota changed."""
    quota = cpu_quota_cores()
    old = torch.get_num_threads()
    if quota != old:
        torch.set_num_threads(quota)
        telemetry.threads(old, quota, quota, step)
        print(f"threads {old} -> {quota} at step {step}", flush=True)


def train(model, x, y):
    telemetry.threads(None, torch.get_num_threads(), cpu_quota_cores(), 0)
    t_start, step_ends = time.time(), []
    if FREEZE_BACKBONE:
        for name, p in model.net.named_parameters():
            p.requires_grad = name.startswith("fc.")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    X, Y = torch.from_numpy(x).float(), torch.from_numpy(y).long()
    steps = 0
    for epoch in range(EPOCHS):
        telemetry.epoch(epoch + 1)
        model.train()
        if FREEZE_BACKBONE:
            model.net.eval()  # frozen weights alone don't stop BatchNorm stat drift
        perm, total, correct, t0 = torch.randperm(len(X)), 0.0, 0, time.time()
        for i in range(0, len(X), BATCH):
            if AUTO_THREADS and steps % THREAD_CHECK_EVERY == 0:
                follow_cpu_quota(steps)
            idx = perm[i:i + BATCH]
            xb = X[idx]
            if torch.rand(1) < 0.5:
                xb = xb.flip(1)  # vertical flip (NHWC)
            if torch.rand(1) < 0.5:
                xb = xb.flip(2)  # horizontal flip
            logits = model(xb)
            loss = F.cross_entropy(logits, Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            correct += (logits.argmax(1) == Y[idx]).sum().item()
            seen = i + len(idx)
            telemetry.batch((epoch * len(X) + seen) / (EPOCHS * len(X)), total / seen, correct / seen,
                            seen / (time.time() - t0), len(idx))
            steps += 1
            if BENCH_MAX_STEPS:
                step_ends.append(time.time())
            if steps == BENCH_MAX_STEPS:
                telemetry.bench(t_start, step_ends, BATCH, torch.get_num_threads())
                return
        print(f"epoch {epoch}: loss {total / len(X):.4f}", flush=True)


def export_onnx(model, path):
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 64, 64, 3), str(path),
                      input_names=["images"], output_names=["logits"],
                      dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)


def evaluate(path, x, y) -> float:
    """Evaluates the exported ONNX file, i.e. exactly the artifact KServe will serve."""
    # ORT defaults to one thread per *host* core; match the pod CPU limit to avoid CFS throttling.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = torch.get_num_threads()
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    preds = np.concatenate([
        sess.run(None, {"images": x[i:i + EVAL_BATCH].astype(np.float32)})[0].argmax(1)
        for i in range(0, len(x), EVAL_BATCH)])
    return float((preds == y).mean())


def log_mlflow(c, role):
    """role: "candidate" / "champion" (bootstrap) / "error" (deploy raised). The model itself stays
    in MinIO; MLflow only records the run and links to it via the model_uri tag."""
    if not os.getenv("MLFLOW_TRACKING_URI"):
        return
    import mlflow
    try:  # tracking is best-effort: an MLflow outage must never block a deployment
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=c["block"]):
            mlflow.set_tags({"role": role, "model_uri": c["uri"], "trained_on_block": c["block"],
                             "static_test_accuracy": str(c["static_test_accuracy"])})
            mlflow.log_params({"model": "resnet50", "block": c["block"], "parent": c["parent"],
                               "n_train": c["n_train"], "img_size": IMG_SIZE, "epochs": EPOCHS,
                               "batch_size": BATCH, "lr": LR, "freeze_backbone": FREEZE_BACKBONE})
            metrics = {"train_seconds": c["train_seconds"]}
            if c["static_test_accuracy"] is not None:
                metrics["static_test_accuracy"] = c["static_test_accuracy"]
            mlflow.log_metrics(metrics)
            mlflow.log_dict(c, "metrics.json")  # same content as candidates/<id>/metrics.json
    except Exception as e:
        print(f"mlflow logging skipped: {e!r}", flush=True)


def already_deployed(block):
    """A redelivered message whose Job died between deploy and ack: the work is already done."""
    models = (compare_and_deploy.read_champion(s3, MODEL_BUCKET, MODEL_PREFIX),
              compare_and_deploy.read_candidate(s3, MODEL_BUCKET, MODEL_PREFIX))
    return any(m and m["block"] == block for m in models)


def process(key, message=None):
    block = Path(key).stem
    print(f"block: s3://{DATA_BUCKET}/{key}", flush=True)
    telemetry.begin(block, EPOCHS, message)

    with telemetry.phase("load_data"):
        x, y = load_npz(DATA_BUCKET, key)
        evaluate_static = EVAL_STATIC and not BENCH_MAX_STEPS
        if evaluate_static:
            x_test, y_test = load_npz(DATA_BUCKET, TEST_KEY)
        champion = compare_and_deploy.read_champion(s3, MODEL_BUCKET, MODEL_PREFIX)
        model = EuroSATNet(pretrained=champion is None)
        if champion:
            raw = s3.get_object(Bucket=MODEL_BUCKET, Key=f"{champion['prefix']}/train/state_dict.pt")
            model.load_state_dict(torch.load(io.BytesIO(raw["Body"].read()), map_location="cpu"))

    t0 = time.time()
    with telemetry.phase("train"):
        train(model, x, y)
    train_s = time.time() - t0
    if BENCH_MAX_STEPS:
        return

    out = Path("/tmp/model")
    out.mkdir(exist_ok=True)
    with telemetry.phase("export"):
        export_onnx(model, out / "model.onnx")
        torch.save(model.state_dict(), out / "state_dict.pt")
    acc = None
    if evaluate_static:
        with telemetry.phase("evaluate"):
            acc = evaluate(out / "model.onnx", x_test, y_test)
        telemetry.test_result(acc)
    if SKIP_DEPLOY:
        print(json.dumps({"skip_deploy": True, "block": block, "static_test_accuracy": acc,
                          "train_seconds": round(train_s, 2)}), flush=True)
        print("SKIP_DEPLOY=1: nothing uploaded, registered or deployed", flush=True)
        return

    # Immutable prefix per candidate; serve/ holds ONLY what storage-initializer should download.
    prefix = f"{MODEL_PREFIX}/candidates/{block}-{int(time.time())}"
    with telemetry.phase("upload"):
        s3.upload_file(str(out / "model.onnx"), MODEL_BUCKET, f"{prefix}/serve/model.onnx")
        s3.upload_file(str(out / "state_dict.pt"), MODEL_BUCKET, f"{prefix}/train/state_dict.pt")
        cand = {"block": block, "prefix": prefix, "uri": f"s3://{MODEL_BUCKET}/{prefix}/serve",
                "static_test_accuracy": acc, "train_seconds": round(train_s, 2), "n_train": int(len(y)),
                "parent": champion["uri"] if champion else None}
        s3.put_object(Bucket=MODEL_BUCKET, Key=f"{prefix}/metrics.json", Body=json.dumps(cand).encode())
    print(json.dumps(cand), flush=True)

    role = "error"  # recorded in MLflow even if the deploy itself fails
    try:
        with telemetry.phase("deploy"):
            deployed = compare_and_deploy.deploy_canary(s3, MODEL_BUCKET, MODEL_PREFIX, cand)
        role = "candidate" if deployed == "canary" else "champion"
    finally:
        log_mlflow(cand, role)


def worker():
    """Trains in a thread: the ~11 min block must not starve the AMQP heartbeat, and the delivery
    tag is only valid on this channel, so the connection stays open and is serviced here until the
    ack. Acking first would lose the block if the pod dies mid-training."""
    if os.getenv("BLOCK_KEY"):  # manual run / debugging
        process(os.environ["BLOCK_KEY"])
        return
    conn = pika.BlockingConnection(pika.URLParameters(os.environ["AMQP_URL"]))
    channel = conn.channel()
    method, _, body = channel.basic_get(QUEUE, auto_ack=False)
    if method is None:  # another job already took the message
        print("queue empty, nothing to do")
        conn.close()
        return
    key, message = parse_message(body)
    if method.redelivered and already_deployed(Path(key).stem):
        print(f"{key} redelivered but already deployed, acking", flush=True)
        channel.basic_ack(method.delivery_tag)
        conn.close()
        return

    failure = []

    def target():
        try:
            process(key, message)
        except BaseException as e:
            failure.append(e)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    while thread.is_alive():
        conn.process_data_events(time_limit=1)
    if failure:  # exits unacked: the broker redelivers when the connection drops
        raise failure[0]
    channel.basic_ack(method.delivery_tag)
    conn.close()


def main():
    telemetry.start(T_PROCESS_START, T_IMPORTS_DONE)
    try:
        worker()
    finally:
        telemetry.linger()


if __name__ == "__main__":
    main()
