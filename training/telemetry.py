"""Live training metrics for Prometheus, shown on the Grafana dashboard.

Scraped every 10 s via manifests/platform/monitoring/trainer-podmonitor.yaml. Best-effort, like
MLflow: if the port cannot be opened the Job still trains, just without live metrics.
"""
import os
import time
from contextlib import contextmanager

from prometheus_client import Gauge, start_http_server

PORT = int(os.getenv("METRICS_PORT", "8000"))
# Keep /metrics up after the last update: the promotion decision is set in the Job's final
# seconds, so without this wait the last 10 s scrape could miss it. Adds this much to Job duration.
LINGER_SECONDS = int(os.getenv("METRICS_LINGER_SECONDS", "15"))
PHASES = ("load_data", "train", "export", "evaluate", "upload", "deploy")

_phase = Gauge("eurosat_train_phase", "1 while the Job is in this phase", ["block", "phase"])
_phase_seconds = Gauge("eurosat_phase_duration_seconds", "Duration of a finished phase", ["block", "phase"])
_epoch = Gauge("eurosat_train_epoch", "Current epoch, 1-based", ["block", "epochs"])
_progress = Gauge("eurosat_train_progress_ratio", "Share of all training batches finished", ["block"])
_loss = Gauge("eurosat_train_loss", "Running mean loss of the current epoch", ["block"])
_accuracy = Gauge("eurosat_train_accuracy", "Running accuracy of the current epoch, on training batches", ["block"])
_speed = Gauge("eurosat_train_images_per_second", "Training speed in the current epoch", ["block"])
_test_accuracy = Gauge("eurosat_test_accuracy", "Candidate accuracy on the fixed test set", ["block"])
_champion_accuracy = Gauge("eurosat_champion_accuracy", "Accuracy of the champion it was compared to", ["block"])
_promoted = Gauge("eurosat_promoted", "1 promoted, 0 rejected, -1 deploy failed", ["block"])

_block = None
_epochs = None


def start():
    try:
        start_http_server(PORT)
    except OSError as e:
        print(f"metrics server not started: {e!r}", flush=True)


def begin(block, epochs):
    global _block, _epochs
    _block, _epochs = block, epochs
    for name in PHASES:  # all rows exist from the start of the Job, so the timeline has a stable shape
        _phase.labels(block, name).set(0)


@contextmanager
def phase(name):
    _phase.labels(_block, name).set(1)
    t0 = time.time()
    try:
        yield
    finally:
        _phase.labels(_block, name).set(0)
        _phase_seconds.labels(_block, name).set(time.time() - t0)


def epoch(number):
    _epoch.labels(_block, str(_epochs)).set(number)


def batch(progress, loss, accuracy, images_per_second):
    _progress.labels(_block).set(progress)
    _loss.labels(_block).set(loss)
    _accuracy.labels(_block).set(accuracy)
    _speed.labels(_block).set(images_per_second)


def test_result(accuracy):
    _test_accuracy.labels(_block).set(accuracy)


def decision(promoted, champ):
    """promoted: True / False / "error", as in train.log_mlflow."""
    _promoted.labels(_block).set({True: 1, False: 0}.get(promoted, -1))
    if champ:
        _champion_accuracy.labels(_block).set(champ["accuracy"])


def linger():
    if _block:  # nothing worth scraping if the Job found the queue empty
        time.sleep(LINGER_SECONDS)
