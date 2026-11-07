#!/usr/bin/env python3
"""Measurement campaigns of WS7. Each writes to experiments/results/<id>-<time>/; run podwatch.py on the
same directory alongside it (done here automatically). Needs: source scripts/dev-env.sh

  x1 --level L2      serving: cold request after scale-to-zero, then warm requests
  x1 --level L3      serving: minReplicas 1, warm requests only
  x2 --level L2      training: ScaledJob cold start with BENCH_MAX_STEPS=1
  x3 --gaps 30,60    serving: fixed idle gap between requests (cold fraction vs reserved resources)
  x4 --seed 0        end-to-end drift scenario through driver.py
  warmup             one throwaway request and bench Job

L1 needs experiments/l1_image.sh setup first, and the images referenced from localhost:5000.
"""
import argparse
import base64
import csv
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from kubernetes import client, config

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
ISVC_PODS = "serving.kserve.io/inferenceservice=eurosat"
TRAIN_JOBS = "scaledjob.keda.sh/name=eurosat-train"
COLUMNS = ["experiment", "level", "gap_s", "rep", "kind", "t_send", "t_recv", "latency_ms", "status"]

sys.path.insert(0, str(ROOT / "experiments"))
from driver import Target, sh  # noqa: E402


class Campaign:
    def __init__(self, name):
        self.dir = ROOT / "experiments/results" / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.dir.mkdir(parents=True)
        self.watcher = subprocess.Popen([PY, str(ROOT / "experiments/podwatch.py"), "--out", str(self.dir)],
                                        stdout=subprocess.DEVNULL)
        (self.dir / "run.json").write_text(json.dumps({
            "t_start": time.time(), "argv": sys.argv, "git_sha": sh("git", "-C", str(ROOT), "rev-parse", "HEAD"),
            "versions_env": (ROOT / "versions.env").read_text()}, indent=2))
        self.file = open(self.dir / "samples.csv", "w", newline="")
        self.writer = csv.DictWriter(self.file, COLUMNS)
        self.writer.writeheader()

    def sample(self, **row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        time.sleep(3)  # last watch events
        self.watcher.terminate()
        self.file.close()
        print(self.dir)


def kube():
    config.load_kube_config(context="thesis")
    return client.CoreV1Api(), client.BatchV1Api(), client.CustomObjectsApi()


def serving_target():
    ip = sh("minikube", "-p", "thesis", "ip")
    port = int(sh("kubectl", "-n", "kourier-system", "get", "svc", "kourier", "-o",
                  'jsonpath={.spec.ports[?(@.name=="http2")].nodePort}'))
    url = sh("kubectl", "-n", "models", "get", "ksvc", "eurosat-predictor", "-o", "jsonpath={.status.url}")
    return Target("champion", url, ip, port, "eurosat", 30, {})


def request_body():
    d = np.load(ROOT / "data/eurosat/test_full.npz")
    return json.dumps({"instances": d["x"][:16].tolist()})


def wait_zero_pods(core, timeout_s=300):
    t0 = time.time()
    while core.list_namespaced_pod("models", label_selector=ISVC_PODS).items:
        if time.time() - t0 > timeout_s:
            raise SystemExit("predictor pods did not scale to zero")
        time.sleep(1)


def set_min_replicas(n):
    sh("kubectl", "-n", "models", "patch", "isvc", "eurosat", "--type", "merge",
       "-p", json.dumps({"spec": {"predictor": {"minReplicas": n}}}))


def call(target, body):
    status, _, t_send, t_recv, latency_ms = target.post(body, 300)
    return dict(t_send=round(t_send, 3), t_recv=round(t_recv, 3), latency_ms=round(latency_ms, 3), status=status)


def x1(a):
    core, _, _ = kube()
    run = Campaign(f"x1-{a.level}")
    target, body = serving_target(), request_body()
    if a.level == "L3":
        set_min_replicas(1)
        call(target, body)
    try:
        for rep in range(a.reps):
            if a.level != "L3":
                wait_zero_pods(core)
                if a.level == "L1":
                    subprocess.run([str(ROOT / "experiments/l1_image.sh"), "evict", "predictor"], check=True)
                target.conn = None
                run.sample(experiment="x1", level=a.level, gap_s="", rep=rep, kind="cold", **call(target, body))
            for _ in range(a.warm):
                run.sample(experiment="x1", level=a.level, gap_s="", rep=rep, kind="warm", **call(target, body))
    finally:
        if a.level == "L3":
            set_min_replicas(0)
        run.close()


def rabbit_publish(core, payload):
    """Through the management API: AMQP itself is not exposed to the host."""
    secret = core.read_namespaced_secret("rabbitmq-default-user", "pipeline").data
    auth = base64.b64encode(base64.b64decode(secret["username"]) + b":" + base64.b64decode(secret["password"])).decode()
    req = urllib.request.Request(
        "http://localhost:15672/api/exchanges/%2F/amq.default/publish",
        data=json.dumps({"properties": {"delivery_mode": 2}, "routing_key": "eurosat-retrain",
                         "payload": json.dumps(payload), "payload_encoding": "string"}).encode(),
        headers={"Authorization": f"Basic {auth}", "Content-Type": "application/json"})
    assert json.load(urllib.request.urlopen(req, timeout=10))["routed"]


def set_bench_steps(custom, steps):
    job = custom.get_namespaced_custom_object("keda.sh", "v1alpha1", "pipeline", "scaledjobs", "eurosat-train")
    env = job["spec"]["jobTargetRef"]["template"]["spec"]["containers"][0]["env"]
    i = next(i for i, e in enumerate(env) if e["name"] == "BENCH_MAX_STEPS")
    path = f"/spec/jobTargetRef/template/spec/containers/0/env/{i}/value"
    sh("kubectl", "-n", "pipeline", "patch", "scaledjob", "eurosat-train", "--type", "json",
       "-p", json.dumps([{"op": "replace", "path": path, "value": str(steps)}]))


def bench_job(core, batch, block="eurosat/blocks/block_00.npz", timeout_s=300):
    known = {j.metadata.name for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items}
    rabbit_publish(core, {"block_key": block, "reason": "bench", "t_published": round(time.time(), 3)})
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        new = [j for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items
               if j.metadata.name not in known]
        if new and (new[0].status.succeeded or new[0].status.failed):
            return bool(new[0].status.succeeded)
        time.sleep(1)
    raise SystemExit("bench Job did not finish")


def x2(a):
    core, batch, custom = kube()
    run = Campaign(f"x2-{a.level}")
    set_bench_steps(custom, 1)
    try:
        for rep in range(a.reps):
            if a.level == "L1":
                subprocess.run([str(ROOT / "experiments/l1_image.sh"), "evict", "trainer"], check=True)
            t_send = time.time()
            ok = bench_job(core, batch)
            run.sample(experiment="x2", level=a.level, gap_s="", rep=rep, kind="cold", t_send=round(t_send, 3),
                       t_recv=round(time.time(), 3), latency_ms="", status=int(ok))
    finally:
        set_bench_steps(custom, 0)
        run.close()


def x3(a):
    """Training side is not swept: every ScaledJob run is cold, so the gap changes nothing there."""
    run = Campaign("x3")
    target, body = serving_target(), request_body()
    try:
        for gap in (float(g) for g in a.gaps.split(",")):
            for rep in range(a.reps):
                time.sleep(gap)
                target.conn = None
                run.sample(experiment="x3", level="", gap_s=gap, rep=rep, kind="request", **call(target, body))
    finally:
        run.close()


def x4(a):
    run_id = f"x4-seed{a.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    out = ROOT / "experiments/results" / run_id
    out.mkdir(parents=True)
    _, _, custom = kube()
    job = custom.get_namespaced_custom_object("keda.sh", "v1alpha1", "pipeline", "scaledjobs", "eurosat-train")
    env = job["spec"]["jobTargetRef"]["template"]["spec"]["containers"][0]["env"]
    i = next(i for i, e in enumerate(env) if e["name"] == "SEED")
    sh("kubectl", "-n", "pipeline", "patch", "scaledjob", "eurosat-train", "--type", "json", "-p", json.dumps(
        [{"op": "replace", "path": f"/spec/jobTargetRef/template/spec/containers/0/env/{i}/value", "value": str(a.seed)}]))
    subprocess.run([PY, str(ROOT / "experiments/reset_pipeline.py")], check=True)
    watcher = subprocess.Popen([PY, str(ROOT / "experiments/podwatch.py"), "--out", str(out)], stdout=subprocess.DEVNULL)
    try:
        subprocess.run([PY, str(ROOT / "experiments/driver.py"), "--run-id", run_id, "--blocks", a.blocks], check=True)
        subprocess.run([PY, str(ROOT / "experiments/export_resources.py"), str(out)], check=True)
    finally:
        time.sleep(3)
        watcher.terminate()
    subprocess.run([PY, str(ROOT / "experiments/reset_pipeline.py"), "--archive", str(out / "lineage")], check=True)
    subprocess.run([PY, str(ROOT / "experiments/phases.py"), str(out)], check=True)


def warmup(_):
    core, batch, custom = kube()
    target = serving_target()
    print("throwaway request:", call(target, request_body())["status"])
    set_bench_steps(custom, 1)
    try:
        print("throwaway bench Job:", bench_job(core, batch))
    finally:
        set_bench_steps(custom, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("x1")
    p.add_argument("--level", choices=["L1", "L2", "L3"], required=True)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--warm", type=int, default=5, help="warm requests per repetition")
    p.set_defaults(fn=x1)
    p = sub.add_parser("x2")
    p.add_argument("--level", choices=["L1", "L2"], required=True)
    p.add_argument("--reps", type=int, default=30)
    p.set_defaults(fn=x2)
    p = sub.add_parser("x3")
    p.add_argument("--gaps", default="30,60,90,120,300,600")
    p.add_argument("--reps", type=int, default=10)
    p.set_defaults(fn=x3)
    p = sub.add_parser("x4")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--blocks", default="0-20")
    p.set_defaults(fn=x4)
    sub.add_parser("warmup").set_defaults(fn=warmup)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
