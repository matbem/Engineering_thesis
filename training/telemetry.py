"""Live training metrics for Prometheus, shown on the Grafana dashboard.

Scraped every 10 s via manifests/platform/monitoring/trainer-podmonitor.yaml. Best-effort: if the port cannot be opened the Job still trains, just without live metrics.

Cold-start timestamps are absolute epoch seconds, so the 10 s scrape does not limit their precision.
They are also logged as one-line JSON, which experiments/lib/podwatch.py keeps after the pod is gone.
"""
import json
import os
import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, start_http_server

PORT = int(os.getenv("METRICS_PORT", "8000"))
# Keep /metrics up after the last update: the last phase ends in the Job's final seconds, so without
# this wait the last 10 s scrape could miss it. Adds this much to Job duration.
LINGER_SECONDS = int(os.getenv("METRICS_LINGER_SECONDS", "15"))
PHASES = ("load_data", "train", "export", "evaluate", "upload", "deploy")

_process_start = Gauge("eurosat_process_start_timestamp", "Epoch seconds at the first line of train.py")
_imports_done = Gauge("eurosat_imports_done_timestamp", "Epoch seconds after the heavy imports")
_phase = Gauge("eurosat_train_phase", "1 while the Job is in this phase", ["block", "phase"])
_phase_seconds = Gauge("eurosat_phase_duration_seconds", "Duration of a finished phase", ["block", "phase"])
_phase_start = Gauge("eurosat_phase_start_timestamp", "Epoch seconds at phase start", ["block", "phase"])
_phase_end = Gauge("eurosat_phase_end_timestamp", "Epoch seconds at phase end", ["block", "phase"])
_epoch = Gauge("eurosat_train_epoch", "Current epoch, 1-based", ["block", "epochs"])
_progress = Gauge("eurosat_train_progress_ratio", "Share of all training batches finished", ["block"])
_loss = Gauge("eurosat_train_loss", "Running mean loss of the current epoch", ["block"])
_accuracy = Gauge("eurosat_train_accuracy", "Running accuracy of the current epoch, on training batches", ["block"])
_speed = Gauge("eurosat_train_images_per_second", "Training speed in the current epoch", ["block"])
_published = Gauge("eurosat_message_published_timestamp", "Epoch seconds the retrain message was published "
                   "(message field t_published); start of the training cold start", ["block"])
_test_accuracy = Gauge("eurosat_test_accuracy", "Candidate accuracy on the static test set (reporting only)", ["block"])
# The speed gauge above is an epoch-cumulative mean and lags minutes behind a resize. Controllers use
# rate(eurosat_train_images_total[1m]) instead (plan-vertical-resize VR2.4).
_images = Counter("eurosat_train_images", "Training images processed", ["block"])
_threads = Gauge("eurosat_train_threads", "torch intra-op threads in use", ["block"])
_quota = Gauge("eurosat_cpu_quota_cores", "Whole cores allowed by the cgroup CPU quota", ["block"])

_block = None
_epochs = None
_durations = {}


def _log(event, **fields):
    print(json.dumps({"telemetry": event, **fields}), flush=True)


def start(process_start, imports_done):
    try:
        start_http_server(PORT)
    except OSError as e:
        print(f"metrics server not started: {e!r}", flush=True)
    _process_start.set(process_start)
    _imports_done.set(imports_done)
    _log("process", process_start=round(process_start, 3), imports_done=round(imports_done, 3))


def begin(block, epochs, message=None):
    global _block, _epochs
    _block, _epochs = block, epochs
    for name in PHASES:  # all rows exist from the start of the Job, so the timeline has a stable shape
        _phase.labels(block, name).set(0)
    if (message or {}).get("t_published"):
        _published.labels(block).set(message["t_published"])
    _log("begin", block=block, t=round(time.time(), 3), message=message)


@contextmanager
def phase(name):
    _phase.labels(_block, name).set(1)
    t0 = time.time()
    _phase_start.labels(_block, name).set(t0)
    try:
        yield
    finally:
        t1 = time.time()
        _phase.labels(_block, name).set(0)
        _phase_seconds.labels(_block, name).set(t1 - t0)
        _phase_end.labels(_block, name).set(t1)
        _durations[name] = t1 - t0
        _log("phase", block=_block, phase=name, start=round(t0, 3), end=round(t1, 3))


def durations():
    """{phase: seconds} of the finished phases of this Job (logged to the MLflow run at the end)."""
    return dict(_durations)


def epoch(number):
    _epoch.labels(_block, str(_epochs)).set(number)


def batch(progress, loss, accuracy, images_per_second, images):
    _images.labels(_block).inc(images)
    _progress.labels(_block).set(progress)
    _loss.labels(_block).set(loss)
    _accuracy.labels(_block).set(accuracy)
    _speed.labels(_block).set(images_per_second)


def threads(old, new, quota, step):
    """old is None for the initial setting at the start of training."""
    _threads.labels(_block).set(new)
    _quota.labels(_block).set(quota)
    if old is not None:
        _log("threads", block=_block, old=old, new=new, quota=quota, step=step, ts=round(time.time(), 3))


def bench(t_start, step_ends, batch_size, threads_at_end):
    """Bench mode only: start of training and end time of every step, for images/s over a step window."""
    _log("bench", block=_block, t_start=round(t_start, 3), step_ends=[round(t, 3) for t in step_ends],
         batch_size=batch_size, threads=threads_at_end)


def test_result(accuracy):
    _test_accuracy.labels(_block).set(accuracy)


def linger():
    if _block:  # nothing worth scraping if the Job found the queue empty
        time.sleep(LINGER_SECONDS)
