#!/usr/bin/env python3
"""Simulates the outside world: replays each block as production traffic, then reveals its labels.

For every block: wait for quiescence -> GET /targets from the monitor -> send all images to each target
URL through the Kourier NodePort -> POST the outcomes -> upload the block -> POST /block_done.

Quiescence means no training in flight and zero predictor pods, so champion and candidate both start
cold. In a shadow evaluation every batch goes to both targets at the same instant, so the two cold
starts compete for the node symmetrically and the images are compared pairwise.

Needs AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY and the MinIO + RabbitMQ port-forwards: source
scripts/dev-env.sh. Writes <--results-dir>/<run_id>/{requests.csv,blocks.csv,decisions.jsonl,run.json}.
"""
import argparse
import base64
import csv
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import boto3
import numpy as np
from kubernetes import client, config

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import grafana  # noqa: E402
COLUMNS = ["block", "idx", "role", "pred", "confidence", "label", "batch", "status", "latency_ms", "cold_flag",
           "t_send", "t_recv"]
BLOCK_COLUMNS = ["block", "t_block_done", "t_job_start", "t_job_end", "t_candidate_revision_created",
                 "t_candidate_deploy_pod_ready", "t_all_pods_zero", "t_first_request", "gap_s", "quiescence_wait_s",
                 "block_s", "warning"]
CLOCK_JUMP_S = 5  # wall clock ran this much more than the monotonic clock: the host slept (suspend stops CLOCK_MONOTONIC)
SLOW_FACTOR = 10  # a block slower than this many times the median of the earlier ones


class ClockWatch:
    """Detects a suspended host or a stalled block. check() is called once per block and returns a warning
    string ("" if all is well). Nothing aborts: the run goes on, the block is flagged in blocks.csv."""

    def __init__(self, wall=time.time, mono=time.monotonic):
        self.wall, self.mono = wall, mono
        self.last = (wall(), mono())
        self.durations = []

    def check(self):
        now = (self.wall(), self.mono())
        d_wall, d_mono = now[0] - self.last[0], now[1] - self.last[1]
        self.last = now
        problems = []
        if d_wall - d_mono > CLOCK_JUMP_S:
            problems.append(f"wall clock jumped {d_wall - d_mono:.0f} s ahead of monotonic (host sleep?)")
        if len(self.durations) >= 3 and d_mono > SLOW_FACTOR * float(np.median(self.durations)):
            problems.append(f"block took {d_mono:.0f} s > {SLOW_FACTOR}x median {np.median(self.durations):.0f} s")
        self.durations.append(d_mono)
        return "; ".join(problems), round(d_mono, 3)
TRAIN_JOBS = "scaledjob.keda.sh/name=eurosat-train"
ISVC_PODS = "serving.kserve.io/inferenceservice=eurosat"


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def http_json(url, payload=None, timeout=120, attempts=5):
    """The monitor is a plain Deployment: tolerate a restart instead of aborting a long run."""
    data = json.dumps(payload).encode() if payload is not None else None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except OSError as e:
            if attempt == attempts - 1:
                raise
            print(f"monitor call failed ({e!r}), retrying", flush=True)
            time.sleep(5)


class Target:
    """One revision behind Kourier. Keeps one connection and its last-request time."""

    def __init__(self, role, url, ip, port, model, cold_gap_s, last_seen):
        self.role, self.host = role, urllib.parse.urlparse(url).netloc
        self.ip, self.port, self.path = ip, port, f"/v1/models/{model}:predict"
        self.cold_gap_s, self.last_seen = cold_gap_s, last_seen
        self.conn = None

    def post(self, body, timeout):
        """Returns (status, response, t_send, t_recv, latency_ms). Only the HTTP exchange is timed."""
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.ip, self.port, timeout=timeout)
        headers = {"Host": self.host, "Content-Type": "application/json"}
        t_send, t0 = time.time(), time.perf_counter_ns()
        self.conn.request("POST", self.path, body, headers)
        resp = self.conn.getresponse()
        raw = resp.read()
        latency_ms = (time.perf_counter_ns() - t0) / 1e6
        return resp.status, json.loads(raw) if resp.status == 200 else None, t_send, time.time(), latency_ms

    def send(self, body, a):
        idle = time.monotonic() - self.last_seen.get(self.host, 0)
        for _ in range(a.retries + 1):
            try:
                result = self.post(body, a.request_timeout)
            except (OSError, http.client.HTTPException) as e:
                print(f"{self.role}: {e!r}", flush=True)
                now = time.time()
                result = 0, None, now, now, 0.0
                self.conn = None
            if result[0] == 200:
                break
            time.sleep(1)
        self.last_seen[self.host] = time.monotonic()
        return (*result, int(idle > self.cold_gap_s))


def replay(block, x, y, targets, a):
    """One batch at a time, sent to every target concurrently."""
    out = []
    interval = a.batch_size / a.rate if a.rate else 0
    with ThreadPoolExecutor(max_workers=max(1, len(targets))) as pool:
        for batch, i in enumerate(range(0, len(x), a.batch_size)):
            started = time.monotonic()
            body = json.dumps({"instances": x[i:i + a.batch_size].tolist()})
            for target, sent in zip(targets, pool.map(lambda t: t.send(body, a), targets)):
                status, resp, t_send, t_recv, latency_ms, cold = sent
                for j, label in enumerate(y[i:i + a.batch_size]):  # a failed request counts as a wrong answer
                    out.append(dict(block=block, idx=i + j, role=target.role,
                                    pred=resp["predictions"][j] if resp else -1,
                                    confidence=resp["confidence"][j] if resp else None, label=int(label),
                                    batch=batch, status=status, latency_ms=round(latency_ms, 3), cold_flag=cold,
                                    t_send=round(t_send, 3), t_recv=round(t_recv, 3)))
            if interval:
                time.sleep(max(0.0, interval - (time.monotonic() - started)))
    return out


class Cluster:
    """Read-only view of what the quiescence conditions depend on."""

    def __init__(self):
        config.load_kube_config(context="thesis")
        self.core, self.batch, self.custom = client.CoreV1Api(), client.BatchV1Api(), client.CustomObjectsApi()
        secret = self.core.read_namespaced_secret("rabbitmq-default-user", "pipeline").data
        self.rabbit = base64.b64encode(
            base64.b64decode(secret["username"]) + b":" + base64.b64decode(secret["password"])).decode()

    def active_jobs(self):
        return [j for j in self.batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items
                if (j.status.active or 0) > 0]

    def queued_messages(self):
        """Ready + unacked. Unacked counts too: a dying pod returns its message a moment later."""
        req = urllib.request.Request("http://localhost:15672/api/queues/%2F/eurosat-retrain",
                                     headers={"Authorization": f"Basic {self.rabbit}"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.load(resp)["messages"]

    def predictor_pods(self):
        return self.core.list_namespaced_pod("models", label_selector=ISVC_PODS).items

    def isvc(self):
        return self.custom.get_namespaced_custom_object(
            "serving.kserve.io", "v1beta1", "models", "inferenceservices", "eurosat")

    def job_times(self, since):
        """(start, end) of the Job created after `since`. Kubernetes reports these at 1 s resolution."""
        jobs = [j for j in self.batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items
                if j.metadata.creation_timestamp.timestamp() >= since - 2 and j.status.start_time]
        if not jobs:
            return None, None
        job = max(jobs, key=lambda j: j.metadata.creation_timestamp)
        end = job.status.completion_time
        return job.status.start_time.timestamp(), end.timestamp() if end else None

    def revision_created(self, name):
        rev = self.custom.get_namespaced_custom_object("serving.knative.dev", "v1", "models", "revisions", name)
        return datetime.fromisoformat(rev["metadata"]["creationTimestamp"]).timestamp()


def unmet_condition(cluster, monitor):
    """The first quiescence condition that does not hold, as a message; None when all do."""
    got = http_json(f"{monitor}/targets")
    if got["phase"] == "training":
        return "training: monitor has a retrain in flight"
    jobs = cluster.active_jobs()
    if jobs:
        return f"training: Job {jobs[0].metadata.name} is active"
    if cluster.queued_messages():
        return "training: message left in queue eurosat-retrain"
    if got["candidate_pending"]:
        status = cluster.isvc().get("status", {})
        predictor = status.get("components", {}).get("predictor", {})
        ready = any(c["type"] == "Ready" and c["status"] == "True" for c in status.get("conditions", []))
        if not ready or predictor.get("latestReadyRevision") != predictor.get("latestCreatedRevision"):
            return (f"candidate: revision {got['candidate_revision']} not Ready "
                    f"(latestReady={predictor.get('latestReadyRevision')})")
    pods = cluster.predictor_pods()
    if pods:
        return f"predictor pods: {len(pods)} left, first {pods[0].metadata.name}"
    return None


def wait_for_quiescence(cluster, monitor, timeout_s, t_block_done):
    """Blocks until training is over, a candidate revision is Ready and every predictor pod is gone.
    Polls every second, which also timestamps the deploy pod while it is up. Aborts the run on timeout:
    a block must never start in an unknown state."""
    t0, last, deploy_pod_ready = time.time(), None, None
    while True:
        unmet = unmet_condition(cluster, monitor)
        revision = http_json(f"{monitor}/targets")["candidate_revision"]
        if revision and deploy_pod_ready is None and any(
                c.type == "Ready" and c.status == "True" for p in cluster.predictor_pods()
                if p.metadata.labels.get("serving.knative.dev/revision") == revision for c in p.status.conditions or []):
            deploy_pod_ready = time.time()
        if unmet is None:
            t_zero = time.time()
            job_start, job_end = cluster.job_times(t_block_done) if t_block_done else (None, None)
            return {"t_job_start": job_start, "t_job_end": job_end, "t_all_pods_zero": t_zero,
                    "t_candidate_deploy_pod_ready": deploy_pod_ready, "quiescence_wait_s": round(t_zero - t0, 3)}
        if unmet.split(":")[0] != last:
            print(f"  waiting: {unmet}", flush=True)
            last = unmet.split(":")[0]
        if time.time() - t0 > timeout_s:
            raise SystemExit(f"not quiescent after {timeout_s} s: {unmet}")
        time.sleep(1)


def block_range(text):
    """"3" or "0-20"."""
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/eurosat"))
    ap.add_argument("--blocks", type=block_range, default=None, help="e.g. 0-20; default: all in manifest.json")
    ap.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--results-dir", type=Path, default=ROOT / "experiments/results",
                    help="parent of <run_id>; run_x.py x4 passes experiments/x4/results")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--rate", type=float, default=0, help="images/s per target; 0 = closed loop")
    ap.add_argument("--wait-for-quiescence", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gap-s", type=float, default=0, help="extra wait after quiescence (inter-arrival sweep)")
    ap.add_argument("--cold-gap-s", type=float, default=30, help="idle time after which a request counts as cold")
    ap.add_argument("--quiescence-timeout-s", type=float, default=900)
    ap.add_argument("--request-timeout-s", dest="request_timeout", type=float, default=300)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--model-name", default="eurosat")
    ap.add_argument("--blocks-prefix", default="eurosat/blocks")
    ap.add_argument("--s3-endpoint", default=os.getenv("S3_ENDPOINT", "http://localhost:9000"))
    a = ap.parse_args()

    data = Path(a.data)
    manifest = json.loads((data / "manifest.json").read_text())
    blocks = a.blocks if a.blocks is not None else range(len(manifest["blocks"]))
    ip = sh("minikube", "-p", "thesis", "ip")
    port = int(sh("kubectl", "-n", "kourier-system", "get", "svc", "kourier", "-o",
                  'jsonpath={.spec.ports[?(@.name=="http2")].nodePort}'))
    monitor = f"http://{ip}:30081"
    s3 = boto3.client("s3", endpoint_url=a.s3_endpoint, region_name="us-east-1")

    out = a.results_dir / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    experiment = a.run_id.split("-")[0]
    meta = {"run_id": a.run_id, "experiment": experiment, "git_sha": sh("git", "-C", str(ROOT), "rev-parse", "HEAD"),
            "git_dirty": bool(sh("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no")),
            "args": {k: str(v) for k, v in vars(a).items()}, "t_start": time.time(), "shadow_mode": "concurrent",
            "versions_env": (ROOT / "versions.env").read_text(), "drift_schedule": manifest.get("drift_schedule")}
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    grafana.annotate(f"{experiment} start {a.run_id}", ["experiment", experiment, a.run_id])
    clock = ClockWatch()

    cluster = Cluster()
    last_seen = {}  # host -> time of the last request, across blocks: that is what makes a request cold
    t_block_done = None
    candidate_revision = None
    with (open(out / "requests.csv", "w", newline="") as f,
          open(out / "blocks.csv", "w", newline="") as bf,
          open(out / "decisions.jsonl", "w") as decisions):
        writer, block_writer = csv.DictWriter(f, COLUMNS), csv.DictWriter(bf, BLOCK_COLUMNS)
        writer.writeheader()
        block_writer.writeheader()
        for k in blocks:
            name = f"block_{k:02d}"
            timing = {}
            if a.wait_for_quiescence:
                timing = wait_for_quiescence(cluster, monitor, a.quiescence_timeout_s, t_block_done)
            time.sleep(a.gap_s)
            got = http_json(f"{monitor}/targets")
            if got["candidate_revision"] != candidate_revision:
                candidate_revision = got["candidate_revision"]
                if candidate_revision:
                    timing["t_candidate_revision_created"] = cluster.revision_created(candidate_revision)
            d = np.load(data / f"{name}.npz")
            targets = [Target(t["role"], t["url"], ip, port, a.model_name, a.cold_gap_s, last_seen)
                       for t in got["targets"]]
            t_first_request = time.time()
            rows = replay(name, d["x"], d["y"], targets, a) if targets else []
            writer.writerows(rows)
            f.flush()
            print(f"{name}: {got['eval_role']}, {len(rows)} records in {time.time() - t_first_request:.1f} s", flush=True)

            for seq, i in enumerate(range(0, len(rows), 500)):
                http_json(f"{monitor}/records", {"block": name, "seq": seq, "records": [
                    {key: r[key] for key in ("idx", "role", "pred", "confidence", "label", "latency_ms", "cold_flag")}
                    for r in rows[i:i + 500]]})
            key = f"{a.blocks_prefix}/{name}.npz"
            s3.upload_file(str(data / f"{name}.npz"), "datasets", key)
            drift = manifest["blocks"][k].get("drift") if k < len(manifest["blocks"]) else None
            result = http_json(f"{monitor}/block_done", {"block": name, "block_key": key, "drift": drift})
            t_block_done = time.time()
            warning, block_s = clock.check()
            if warning:
                print(f"  WARNING {name}: {warning}", flush=True)
            block_writer.writerow({"block": name, "t_block_done": round(t_block_done, 3),
                                   "t_first_request": round(t_first_request, 3), "gap_s": a.gap_s,
                                   "block_s": block_s, "warning": warning,
                                   **{k: round(v, 3) if isinstance(v, float) else v for k, v in timing.items()}})
            bf.flush()
            decisions.write(json.dumps({"t": t_block_done, **result}) + "\n")
            decisions.flush()
            print(f"  {json.dumps(result)}", flush=True)
    meta["t_end"] = time.time()
    meta["grafana"] = grafana.links(meta["t_start"] - 60, meta["t_end"] + 60)
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    grafana.annotate(f"{experiment} end {a.run_id}", ["experiment", experiment, a.run_id])
    print(f"done: {out}")


if __name__ == "__main__":
    sys.exit(main())
