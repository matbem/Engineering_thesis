#!/usr/bin/env python3
"""Measurement campaigns of WS7. Each writes to experiments/results/<id>-<time>/; run podwatch.py on the
same directory alongside it (done here automatically). Needs: source scripts/dev-env.sh

  x1 --levels L2,L1,L3 --batch 16   E1 serving cold start; levels interleaved per repetition
                     (L1/L2: cold request after scale-to-zero, then warm; L3: minReplicas 1, warm only)
  x2 --level L2|L1|WARMPOD           E2 training cold start, BENCH_MAX_STEPS=1 (WARMPOD: exec in a kept pod)
  x3 --gaps 30,60    serving: fixed idle gap between requests (superseded by x3a)
  x3a --w-s 36       E3a open-loop Poisson points lambda*W in {0.25..4}, minReplicas 0, + --control-point
  x3b                E3b open-loop staircase of rates up and down, 0 -> N -> 0 pods
  x4 --seeds 0,1,2   E5 end-to-end drift scenario through driver.py, seeds back to back
  x5 --cores 1,2,4   training: CPU scaling curve, fixed threads = cores, BENCH_MAX_STEPS bench Jobs
  x6                 training: in-place resize 2 -> 4 during a bench Job (latency chain) + infeasible requests
  x7 --conditions S2,Smax,C2   training: controller vs static sizing, full Jobs with SKIP_DEPLOY=1
  warmup             one throwaway request and bench Job
  serving-config     apply KNATIVE_TARGET / KNATIVE_WINDOW / PREDICTOR_MAX_REPLICAS (versions.env) to the ISVC
  measure-w          W = last response -> predictor pod terminating, repeated (CP0.2, E3a --w-s)
  idle-check         exit 1 unless: zero predictor pods, no running training Job, empty retrain queue

L1 needs experiments/l1_image.sh setup first, and the images referenced from localhost:5000.
"""
import argparse
import base64
import copy
import csv
import json
import random
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from fractions import Fraction
from pathlib import Path

import numpy as np
from kubernetes import client, config

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
ISVC_PODS = "serving.kserve.io/inferenceservice=eurosat"
TRAIN_JOBS = "scaledjob.keda.sh/name=eurosat-train"
COLUMNS = ["experiment", "level", "batch", "gap_s", "rep", "kind", "t_send", "t_recv", "latency_ms", "status",
           "pull_s"]

sys.path.insert(0, str(ROOT / "experiments"))
import grafana  # noqa: E402
import loadgen  # noqa: E402
from driver import Target, sh  # noqa: E402


def versions():
    """versions.env as a dict (the single source of truth for every tunable)."""
    return dict(line.split("=", 1) for line in (ROOT / "versions.env").read_text().splitlines()
                if "=" in line and not line.lstrip().startswith("#"))


class Campaign:
    """One result directory: podwatch alongside, samples.csv, run.json (t_start, t_end, Grafana links) and a
    Grafana annotation at start and end (tags: experiment, run_id, condition)."""

    def __init__(self, name, columns=COLUMNS, experiment=None):
        self.run_id = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.experiment = experiment or name.split("-")[0]
        self.dir = ROOT / "experiments/results" / self.run_id
        self.dir.mkdir(parents=True)
        self.watcher = subprocess.Popen([PY, str(ROOT / "experiments/podwatch.py"), "--out", str(self.dir)],
                                        stdout=subprocess.DEVNULL)
        self.meta = {"run_id": self.run_id, "experiment": self.experiment, "t_start": time.time(), "argv": sys.argv,
                     "git_sha": sh("git", "-C", str(ROOT), "rev-parse", "HEAD"),
                     "git_dirty": bool(sh("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no")),
                     "versions_env": (ROOT / "versions.env").read_text()}
        self.write_meta()
        self.file = open(self.dir / "samples.csv", "w", newline="")
        self.writer = csv.DictWriter(self.file, columns, extrasaction="ignore")
        self.writer.writeheader()
        self.mark("start")

    def write_meta(self):
        (self.dir / "run.json").write_text(json.dumps(self.meta, indent=2))

    def mark(self, what, condition=""):
        grafana.annotate(f"{self.experiment} {what} {self.run_id} {condition}".strip(),
                         ["experiment", self.experiment, self.run_id, condition])

    def sample(self, **row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        time.sleep(3)  # last watch events
        self.watcher.terminate()
        self.file.close()
        self.meta["t_end"] = time.time()
        self.meta["grafana"] = grafana.links(self.meta["t_start"] - 60, self.meta["t_end"] + 60)
        self.write_meta()
        self.mark("end")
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


def request_body(batch=16):
    d = np.load(ROOT / "data/eurosat/test_full.npz")
    return json.dumps({"instances": d["x"][:batch].tolist()})


def wait_zero_pods(core, timeout_s=300):
    """Terminating pods count: the cold start of the next request must not find any predictor pod."""
    t0 = time.time()
    while core.list_namespaced_pod("models", label_selector=ISVC_PODS).items:
        if time.time() - t0 > timeout_s:
            raise SystemExit("predictor pods did not scale to zero")
        time.sleep(1)


def isvc_ready(custom):
    isvc = custom.get_namespaced_custom_object("serving.kserve.io", "v1beta1", "models", "inferenceservices", "eurosat")
    status = isvc.get("status", {})
    pred = status.get("components", {}).get("predictor", {})
    ready = any(c["type"] == "Ready" and c["status"] == "True" for c in status.get("conditions", []))
    latest = pred.get("latestCreatedRevision")
    return latest if ready and latest and latest == pred.get("latestReadyRevision") else None


def wait_isvc_ready(custom, timeout_s=300):
    """Until the newest revision is Ready (a patch of the predictor template creates a new revision)."""
    t0 = time.time()
    time.sleep(2)  # let the controller observe the patch before the first check
    while not (latest := isvc_ready(custom)):
        if time.time() - t0 > timeout_s:
            raise SystemExit("ISVC eurosat did not become Ready")
        time.sleep(1)
    return latest


def wait_ready_pod(core, custom, timeout_s=300):
    """Until a Ready predictor pod of the newest revision exists (L3: minReplicas 1)."""
    latest, t0 = wait_isvc_ready(custom, timeout_s), time.time()
    while time.time() - t0 < timeout_s:
        for pod in core.list_namespaced_pod("models", label_selector=f"serving.knative.dev/revision={latest}").items:
            if not pod.metadata.deletion_timestamp and any(
                    c.type == "Ready" and c.status == "True" for c in pod.status.conditions or []):
                return pod.metadata.name
        time.sleep(1)
    raise SystemExit("no Ready predictor pod")


def isvc_patch(**kv):
    sh("kubectl", "-n", "models", "patch", "isvc", "eurosat", "--type", "merge", "-p", json.dumps(kv))


def set_min_replicas(n):
    """Changes the revision template (min-scale annotation): Knative creates a new revision."""
    isvc_patch(spec={"predictor": {"minReplicas": n}})


def annotation_patch(kv):
    """Merge-patch body for ISVC annotations. Short keys (target, window, ...) mean autoscaling.knative.dev/<key>;
    None removes the annotation."""
    full = {(k if "/" in k else f"autoscaling.knative.dev/{k}"): (None if v is None else str(v)) for k, v in kv.items()}
    return {"metadata": {"annotations": full}}


def set_isvc_annotations(**kv):
    """e.g. set_isvc_annotations(window="60s"). Creates a new revision: wait_isvc_ready + wait_zero_pods after."""
    isvc_patch(**annotation_patch(kv))


def serving_config_patch(env, storage_uri=None):
    """Campaign serving settings (plan-campaign CP1); canaryTrafficPercent removed = newest revision gets 100%."""
    predictor = {"minReplicas": 0, "maxReplicas": int(env["PREDICTOR_MAX_REPLICAS"]), "canaryTrafficPercent": None}
    if storage_uri:
        predictor["model"] = {"storageUri": storage_uri}
    return {**annotation_patch({"target": env["KNATIVE_TARGET"], "window": env["KNATIVE_WINDOW"],
                                "target-burst-capacity": "-1"}), "spec": {"predictor": predictor}}


def serving_config(a):
    _, _, custom = kube()
    isvc_patch(**serving_config_patch(versions(), a.storage_uri))
    latest = wait_isvc_ready(custom)
    rev = custom.get_namespaced_custom_object("serving.knative.dev", "v1", "models", "revisions", latest)
    ann = rev["metadata"]["annotations"]
    print(f"{latest}: " + ", ".join(f"{k}={ann.get(f'autoscaling.knative.dev/{k}')}"
                                    for k in ("target", "window", "max-scale", "min-scale", "target-burst-capacity")))


def call(target, body):
    status, _, t_send, t_recv, latency_ms = target.post(body, 300)
    return dict(t_send=round(t_send, 3), t_recv=round(t_recv, 3), latency_ms=round(latency_ms, 3), status=status)


def x1(a):
    """Levels interleaved per repetition, so a slow drift of the host spreads over all of them. L3 switches
    minReplicas to 1 and back each time: both switches create a revision, its deploy-time pod shows up in
    podevents (phases.py start_kind=deploy) and is gone again before the next cold request."""
    core, _, custom = kube()
    levels = a.levels.split(",")
    run = Campaign(f"x1-{'-'.join(levels)}-b{a.batch}", experiment="x1")
    target, body = serving_target(), request_body(a.batch)
    common = dict(experiment="x1", batch=a.batch, gap_s="")
    try:
        for rep in range(a.reps):
            for level in levels:
                run.mark(f"rep {rep}", level)
                if level == "L3":
                    set_min_replicas(1)
                    wait_ready_pod(core, custom)
                    target.conn = None
                    run.sample(level=level, rep=rep, kind="l3_first", **common, **call(target, body))
                    for _ in range(a.warm):
                        run.sample(level=level, rep=rep, kind="warm", **common, **call(target, body))
                    set_min_replicas(0)
                    wait_isvc_ready(custom)
                    continue
                wait_zero_pods(core)
                if level == "L1":
                    subprocess.run([str(ROOT / "experiments/l1_image.sh"), "evict", "predictor"], check=True)
                target.conn = None
                t_cold = time.time()
                cold = call(target, body)
                pull = pull_seconds(run.dir, "eurosat-predictor", t_cold)
                run.sample(level=level, rep=rep, kind="cold", pull_s=pull, **common, **cold)
                check_l1_pull(level, rep, pull)
                for _ in range(a.warm):
                    run.sample(level=level, rep=rep, kind="warm", **common, **call(target, body))
        wait_zero_pods(core)
    finally:
        if "L3" in levels:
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


CONTAINER = "/spec/jobTargetRef/template/spec/containers/0"


def set_env(custom, values):
    """values: {env name: value} on the ScaledJob's train container; every name must already exist."""
    job = custom.get_namespaced_custom_object("keda.sh", "v1alpha1", "pipeline", "scaledjobs", "eurosat-train")
    env = job["spec"]["jobTargetRef"]["template"]["spec"]["containers"][0]["env"]
    index = {e["name"]: i for i, e in enumerate(env)}
    ops = [{"op": "replace", "path": f"{CONTAINER}/env/{index[k]}/value", "value": str(v)} for k, v in values.items()]
    sh("kubectl", "-n", "pipeline", "patch", "scaledjob", "eurosat-train", "--type", "json", "-p", json.dumps(ops))


def set_bench_steps(custom, steps):
    set_env(custom, {"BENCH_MAX_STEPS": steps})


def set_cpu(cores, memory="5Gi"):
    """Guaranteed QoS: requests = limits. Applies to Jobs created after the patch (rollout: gradual)."""
    res = {"cpu": str(cores), "memory": memory}
    sh("kubectl", "-n", "pipeline", "patch", "scaledjob", "eurosat-train", "--type", "json", "-p", json.dumps(
        [{"op": "replace", "path": f"{CONTAINER}/resources", "value": {"requests": res, "limits": res}}]))


def wait_no_running_job(batch, timeout_s=1800):
    """Between ScaledJob patches: a Job still running would mix two conditions."""
    t0 = time.time()
    while any(j.status.active for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items):
        if time.time() - t0 > timeout_s:
            raise SystemExit("a training Job is still running")
        time.sleep(2)


def run_job(core, batch, block="eurosat/blocks/block_00.npz", timeout_s=300, reason="bench"):
    """Publishes one retrain message and returns the finished Job it created."""
    known = {j.metadata.name for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items}
    rabbit_publish(core, {"block_key": block, "reason": reason, "t_published": round(time.time(), 3)})
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        new = [j for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items
               if j.metadata.name not in known]
        if new and (new[0].status.succeeded or new[0].status.failed):
            return new[0]
        time.sleep(1)
    raise SystemExit("Job did not finish")


def bench_job(core, batch, block="eurosat/blocks/block_00.npz", timeout_s=300):
    return bool(run_job(core, batch, block, timeout_s).status.succeeded)


def job_telemetry(core, job):
    """JSON telemetry lines of the Job's pod (still there: successfulJobsHistoryLimit keeps it)."""
    pods = core.list_namespaced_pod("pipeline", label_selector=f"job-name={job.metadata.name}").items
    pod = pods[0]
    lines = core.read_namespaced_pod_log(pod.metadata.name, "pipeline").splitlines()
    return pod, [json.loads(line) for line in lines if line.startswith('{"telemetry"')]


PULL_TIME = re.compile(r'Successfully pulled image "[^"]*" in (?:(\d+)m)?([\d.]+)(ms|s)')
L1_MIN_PULL_S = 1.0  # a real pull of the predictor (579 MB) or trainer (1.6 GB) takes seconds; a cached one ~0.1 s


def pull_seconds(run_dir, image, since, wait_s=5, until=float("inf")):
    """Longest kubelet pull of `image` (a substring) after `since`, from podevents.csv: seconds, 0.0 when
    every pod found it "already present", "" when podwatch saw no event (waits wait_s for late events)."""
    deadline = time.time() + wait_s
    while True:
        found = []
        with open(run_dir / "podevents.csv") as f:
            for r in csv.DictReader(f):
                if r["event"] != "pulled" or not since <= float(r["t"]) <= until or image not in r["detail"]:
                    continue
                m = PULL_TIME.search(r["detail"])
                if m:
                    minutes, value, unit = m.groups()
                    found.append(int(minutes or 0) * 60 + float(value) / (1000 if unit == "ms" else 1))
                elif "already present" in r["detail"]:
                    found.append(0.0)
        if found or time.time() > deadline:
            return round(max(found), 3) if found else ""
        time.sleep(1)


def check_l1_pull(level, rep, pull):
    """An L1 repetition whose image was not really pulled measures L2: stop instead of collecting it."""
    if level == "L1" and (pull == "" or pull < L1_MIN_PULL_S):
        raise SystemExit(f"L1 rep {rep}: image pull took {pull!r} s (< {L1_MIN_PULL_S} s): the image was still "
                         f"cached, eviction did not work (experiments/l1_image.sh evict)")


def window_ips(bench, first, last):
    """Images/s over steps first..last (1-based, inclusive): (last - first + 1) batches."""
    ends = bench["step_ends"]
    return bench["batch_size"] * (last - first + 1) / (ends[last - 1] - ends[first - 2])


X2_COLUMNS = ["level", "rep", "pod", "ok", "t_send", "process_start", "imports_done", "load_data_start",
              "load_data_end", "train_start", "t_end", "send_to_process_s", "imports_s", "to_load_data_s",
              "load_data_s", "to_train_s", "send_to_train_s", "pull_s"]
WARM_POD = "eurosat-warmpod"
BLOCK = "eurosat/blocks/block_00.npz"


def telemetry_phases(tel):
    """Startup stamps from the trainer's JSON telemetry lines (training/telemetry.py)."""
    out = {}
    for t in tel:
        if t["telemetry"] == "process":
            out.update(process_start=t["process_start"], imports_done=t["imports_done"])
        elif t["telemetry"] == "phase" and t["phase"] == "load_data":
            out.update(load_data_start=t["start"], load_data_end=t["end"])
        elif t["telemetry"] == "phase" and t["phase"] == "train":
            out["train_start"] = t["start"]
    return out


def x2_row(level, rep, pod, ok, t_send, t_end, stamps):
    row = dict(level=level, rep=rep, pod=pod, ok=int(ok), t_send=round(t_send, 3), t_end=round(t_end, 3), **stamps)

    def d(a, b):
        return round(stamps[b] - (t_send if a == "t_send" else stamps[a]), 3) \
            if b in stamps and (a == "t_send" or a in stamps) else ""
    row.update(send_to_process_s=d("t_send", "process_start"), imports_s=d("process_start", "imports_done"),
               to_load_data_s=d("imports_done", "load_data_start"), load_data_s=d("load_data_start", "load_data_end"),
               to_train_s=d("load_data_end", "train_start"), send_to_train_s=d("t_send", "train_start"))
    return row


def warm_pod_manifest(scaledjob):
    """The ScaledJob's pod spec (same image digest, resources, env), kept alive with sleep. Without the
    scaledjob.keda.sh/name and thesis.agh/vresize labels: KEDA, podwatch and vresizer ignore it."""
    spec = copy.deepcopy(scaledjob["spec"]["jobTargetRef"]["template"]["spec"])
    ctr = spec["containers"][0]
    ctr["command"], ctr["args"] = ["sleep", "infinity"], []
    over = {"BENCH_MAX_STEPS": "1", "SKIP_DEPLOY": "1", "BLOCK_KEY": BLOCK, "METRICS_LINGER_SECONDS": "0"}
    ctr["env"] = [e for e in ctr.get("env", []) if e["name"] not in over] + \
        [{"name": k, "value": v} for k, v in over.items()]
    return {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": WARM_POD, "namespace": "pipeline",
                                                            "labels": {"app": WARM_POD}}, "spec": spec}


def start_warm_pod(core, custom):
    job = custom.get_namespaced_custom_object("keda.sh", "v1alpha1", "pipeline", "scaledjobs", "eurosat-train")
    subprocess.run(["kubectl", "apply", "-f", "-"], input=json.dumps(warm_pod_manifest(job)), text=True,
                   check=True, capture_output=True)
    subprocess.run(["kubectl", "-n", "pipeline", "wait", "--for=condition=Ready", f"pod/{WARM_POD}",
                    "--timeout=300s"], check=True, capture_output=True)


def x2(a):
    core, batch, custom = kube()
    run = Campaign(f"x2-{a.level}", experiment="x2")
    out = open(run.dir / "x2.csv", "w", newline="")
    writer = csv.DictWriter(out, X2_COLUMNS)
    writer.writeheader()
    jobs_before = {j.metadata.name for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items}
    if a.level == "WARMPOD":
        start_warm_pod(core, custom)
    else:
        set_bench_steps(custom, 1)
    try:
        for rep in range(a.reps):
            if a.level == "L1":
                subprocess.run([str(ROOT / "experiments/l1_image.sh"), "evict", "trainer"], check=True)
            t_send = time.time()
            if a.level == "WARMPOD":
                res = subprocess.run(["kubectl", "-n", "pipeline", "exec", WARM_POD, "--", "python", "train.py"],
                                     capture_output=True, text=True, timeout=600)
                ok, pod = res.returncode == 0, WARM_POD
                tel = [json.loads(x) for x in res.stdout.splitlines() if x.startswith('{"telemetry"')]
                with open(run.dir / "telemetry.jsonl", "a") as f:
                    f.writelines(json.dumps({"pod": f"{WARM_POD}-rep{rep}", **t}) + "\n" for t in tel)
            else:
                job = run_job(core, batch)
                ok = bool(job.status.succeeded)
                pod_obj, tel = job_telemetry(core, job)
                pod = pod_obj.metadata.name
            t_end = time.time()
            run.sample(experiment="x2", level=a.level, batch="", gap_s="", rep=rep, kind="cold",
                       t_send=round(t_send, 3), t_recv=round(t_end, 3), latency_ms="", status=int(ok))
            row = x2_row(a.level, rep, pod, ok, t_send, t_end, telemetry_phases(tel))
            row["pull_s"] = "" if a.level == "WARMPOD" else pull_seconds(run.dir, "eurosat-trainer", t_send)
            writer.writerow(row)
            out.flush()
            print(row, flush=True)
            check_l1_pull(a.level, rep, row["pull_s"])
        if a.level == "WARMPOD":
            new = {j.metadata.name for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items}
            (run.dir / "warmpod_check.json").write_text(json.dumps({"keda_jobs_created": sorted(new - jobs_before)}))
    finally:
        out.close()
        if a.level == "WARMPOD":
            sh("kubectl", "-n", "pipeline", "delete", "pod", WARM_POD, "--wait=true")
        else:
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


LOAD_COLUMNS = loadgen.COLUMNS + ["point", "lw", "w_s", "window", "run", "direction"]


def load(run, target, body, segments, seed):
    loadgen.run((target.ip, target.port, target.host), body, segments, seed, lambda row: run.sample(**row))


def x3a(a):
    """Sparse Poisson traffic at lambda*W points, minReplicas 0. Each point starts at zero pods; its first
    request is always cold and flagged burnin=1, and the Poisson arrivals start once it has returned (a pod has
    just become Ready). Points in a seeded random order."""
    core, _, custom = kube()
    run = Campaign("x3a", LOAD_COLUMNS)
    target, body = serving_target(), request_body(16)
    points = [float(x) for x in a.lw.split(",")]
    random.Random(a.seed).shuffle(points)
    window = versions()["KNATIVE_WINDOW"]
    tasks = [(lw, a.w_s, window) for lw in points]
    if a.control_point:
        tasks.append((1.0, a.w_control_s, "60s"))
    (run.dir / "points.json").write_text(json.dumps(tasks))
    current = window
    try:
        for k, (lw, w, win) in enumerate(tasks):
            if win != current:
                set_isvc_annotations(window=win)
                wait_isvc_ready(custom)
                current = win
            wait_zero_pods(core, timeout_s=900)
            run.mark(f"point {k} lw={lw} W={w}s window={win}", f"lw{lw}")
            rate = lw / w
            print(f"point {k}: lambda*W={lw}, W={w} s, window {win}, rate {rate:.4f} req/s, "
                  f"~{(a.n + 1) / rate / 60:.0f} min", flush=True)
            load(run, target, body, [loadgen.Segment(rate, n_requests=a.n + 1, label=f"lw{lw}", burnin=True,
                                                     extra=dict(point=k, lw=lw, w_s=w, window=win))],
                 a.seed * 1000 + k)
        wait_zero_pods(core, timeout_s=900)
    finally:
        if current != window:
            set_isvc_annotations(window=window)
            wait_isvc_ready(custom)
        run.close()


def parse_rate(text):
    return float(Fraction(text))


def x3b(a):
    """Staircase of open-loop Poisson rates up and back down, from zero pods, then idle until zero again."""
    core, _, _ = kube()
    run = Campaign("x3b", LOAD_COLUMNS)
    target, body = serving_target(), request_body(16)
    levels = [parse_rate(x) for x in a.levels.split(",")]
    steps = [(r, "up") for r in levels] + [(r, "down") for r in levels[-2::-1]]
    try:
        for r in range(a.runs):
            wait_zero_pods(core, timeout_s=900)
            run.mark(f"run {r}", f"run{r}")
            segments = [loadgen.Segment(rate, duration_s=a.hold_s, label=f"{d}{rate:g}",
                                        extra=dict(run=r, direction=d)) for rate, d in steps]
            load(run, target, body, segments, a.seed * 100 + r)
            t_idle = time.time()
            wait_zero_pods(core, timeout_s=900)
            print(f"run {r}: zero pods {time.time() - t_idle:.0f} s after the last response", flush=True)
    finally:
        run.close()


def x4(a):
    for seed in [int(s) for s in a.seeds.split(",")]:
        x4_seed(seed, a.blocks)


def x4_seed(seed, blocks):
    run_id = f"x4-seed{seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    out = ROOT / "experiments/results" / run_id
    out.mkdir(parents=True)
    _, _, custom = kube()
    job = custom.get_namespaced_custom_object("keda.sh", "v1alpha1", "pipeline", "scaledjobs", "eurosat-train")
    env = job["spec"]["jobTargetRef"]["template"]["spec"]["containers"][0]["env"]
    i = next(i for i, e in enumerate(env) if e["name"] == "SEED")
    sh("kubectl", "-n", "pipeline", "patch", "scaledjob", "eurosat-train", "--type", "json", "-p", json.dumps(
        [{"op": "replace", "path": f"/spec/jobTargetRef/template/spec/containers/0/env/{i}/value", "value": str(seed)}]))
    subprocess.run([PY, str(ROOT / "experiments/reset_pipeline.py")], check=True)
    watcher = subprocess.Popen([PY, str(ROOT / "experiments/podwatch.py"), "--out", str(out)], stdout=subprocess.DEVNULL)
    try:
        subprocess.run([PY, str(ROOT / "experiments/driver.py"), "--run-id", run_id, "--blocks", blocks], check=True)
        subprocess.run([PY, str(ROOT / "experiments/export_resources.py"), str(out)], check=True)
    finally:
        time.sleep(3)
        watcher.terminate()
    subprocess.run([PY, str(ROOT / "experiments/reset_pipeline.py"), "--archive", str(out / "lineage")], check=True)
    subprocess.run([PY, str(ROOT / "experiments/phases.py"), str(out)], check=True)


X5_COLUMNS = ["cores", "rep", "pod", "job_ok", "threads", "images_per_s", "train_phase_s", "job_s", "qos"]


def x5(a):
    """CPU scaling curve (plan-vertical-resize VR1): fixed threads = cores, Guaranteed QoS, BENCH_MAX_STEPS steps.
    Repetitions are the outer loop, so a slow drift of the host spreads over all core counts."""
    core, batch, custom = kube()
    cores = [int(c) for c in a.cores.split(",")]
    run = Campaign("x5")
    out = open(run.dir / "x5.csv", "w", newline="")
    writer = csv.DictWriter(out, X5_COLUMNS)
    writer.writeheader()
    try:
        for rep in range(a.reps):
            for n in cores:
                wait_no_running_job(batch)
                set_cpu(n)
                set_env(custom, {"TORCH_THREADS": n, "BENCH_MAX_STEPS": a.steps})
                t0 = time.time()
                job = run_job(core, batch, timeout_s=900, reason="x5")
                pod, tel = job_telemetry(core, job)
                bench = next((t for t in tel if t["telemetry"] == "bench"), None)
                phase = next((t for t in tel if t["telemetry"] == "phase" and t["phase"] == "train"), None)
                row = dict(cores=n, rep=rep, pod=pod.metadata.name, job_ok=int(bool(job.status.succeeded)),
                           threads=bench["threads"] if bench else "", qos=pod.status.qos_class,
                           images_per_s=round(window_ips(bench, a.skip + 1, a.steps), 3) if bench else "",
                           train_phase_s=round(phase["end"] - phase["start"], 3) if phase else "",
                           job_s=round(time.time() - t0, 3))
                writer.writerow(row)
                out.flush()
                print(row, flush=True)
    finally:
        out.close()
        wait_no_running_job(batch)
        set_cpu(2)
        set_env(custom, {"TORCH_THREADS": "auto", "BENCH_MAX_STEPS": 0})
        run.close()


def set_vresize_label(value):
    """Opt-in label of the controller on the Job template ("on" / "off")."""
    sh("kubectl", "-n", "pipeline", "patch", "scaledjob", "eurosat-train", "--type", "json", "-p", json.dumps(
        [{"op": "add", "path": "/spec/jobTargetRef/template/metadata/labels/thesis.agh~1vresize", "value": value}]))


def resize(core, pod, cores):
    """Strategic merge patch on pods/<p>/resize (a JSON merge patch drops memory: docs/spikes.md VR0.1)."""
    q = str(cores)
    core.patch_namespaced_pod_resize(pod, "pipeline", {"spec": {"containers": [{"name": "train", "resources": {
        "requests": {"cpu": q}, "limits": {"cpu": q}}}]}}, _content_type="application/strategic-merge-patch+json")


def parse_cpu(q):
    q = str(q)
    return float(q[:-1]) / 1000 if q.endswith("m") else float(q)


def allocated_cpu(pod):
    cs = (pod.status.container_statuses or [None])[0]
    return parse_cpu((cs.allocated_resources or {}).get("cpu")) if cs and cs.allocated_resources else None


def start_job(core, batch, reason, block="eurosat/blocks/block_00.npz", timeout_s=600):
    """Publishes one message, returns the new trainer pod once its train phase has started (load_data logged)."""
    known = {p.metadata.name for p in core.list_namespaced_pod("pipeline", label_selector=TRAIN_JOBS).items}
    rabbit_publish(core, {"block_key": block, "reason": reason, "t_published": round(time.time(), 3)})
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        new = [p for p in core.list_namespaced_pod("pipeline", label_selector=TRAIN_JOBS).items
               if p.metadata.name not in known]
        if new and new[0].status.phase == "Running":
            log = core.read_namespaced_pod_log(new[0].metadata.name, "pipeline")
            if '"phase": "load_data"' in log:
                return new[0].metadata.name, time.time() - t0
        if new and new[0].status.phase in ("Succeeded", "Failed"):
            raise SystemExit(f"{new[0].metadata.name} ended before training")
        time.sleep(0.5)
    raise SystemExit("trainer pod did not start training")


def cgroup_quota(pod):
    out = subprocess.run(["kubectl", "-n", "pipeline", "exec", pod, "--", "cat", "/sys/fs/cgroup/cpu.max"],
                         capture_output=True, text=True, timeout=10).stdout.split()
    return int(out[0]) / int(out[1]) if out and out[0] != "max" else None


def wait_pod_done(core, pod, timeout_s=1800, every=None):
    """Polls until the pod ends; every(pod) is called on each poll."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        p = core.read_namespaced_pod(pod, "pipeline")
        if every:
            every(p)
        if p.status.phase in ("Succeeded", "Failed"):
            return p
        time.sleep(2)
    raise SystemExit(f"{pod} did not finish")


def step_rate(bench, t_from, t_to):
    """Images/s of the steps that ended inside [t_from, t_to]."""
    ends = [t for t in bench["step_ends"] if t_from <= t <= t_to]
    return bench["batch_size"] * (len(ends) - 1) / (ends[-1] - ends[0]) if len(ends) > 2 else None


def t90(bench, t_patch, target):
    """Seconds from the patch to the first 5-step window at >= 90% of the new steady rate."""
    e = bench["step_ends"]
    for i in range(len(e) - 5):
        if e[i] > t_patch and bench["batch_size"] * 5 / (e[i + 5] - e[i]) >= 0.9 * target:
            return e[i + 5] - t_patch
    return None


X6_COLUMNS = ["rep", "kind", "pod", "cpu_to", "t_patch", "patch_rtt_s", "allocated_s", "cgroup_s", "threads_s",
              "threads_step", "ips_before", "ips_after", "t90_s", "pending_reason", "pending_s", "pending_message",
              "restarts", "job_ok"]


def x6(a):
    """Resize mechanics (plan-vertical-resize X6). The controller is kept out: label off on the Job template."""
    core, batch, custom = kube()
    run = Campaign("x6")
    out = open(run.dir / "x6.csv", "w", newline="")
    writer = csv.DictWriter(out, X6_COLUMNS)
    writer.writeheader()
    wait_no_running_job(batch)
    set_cpu(2)
    set_vresize_label("off")
    set_env(custom, {"TORCH_THREADS": "auto", "BENCH_MAX_STEPS": a.steps})
    kinds = ["feasible"] * a.reps + ["infeasible"] * a.infeasible
    try:
        for rep, kind in enumerate(kinds):
            wait_no_running_job(batch)
            pod, _ = start_job(core, batch, "x6")
            time.sleep(a.before_s)
            target = a.to if kind == "feasible" else a.infeasible_cpu
            t_patch = time.time()
            resize(core, pod, target)
            row = dict(rep=rep, kind=kind, pod=pod, cpu_to=target, t_patch=round(t_patch, 3),
                       patch_rtt_s=round(time.time() - t_patch, 4))
            if kind == "feasible":
                while True:  # tight loop: the API round trip itself is the resolution
                    if allocated_cpu(core.read_namespaced_pod(pod, "pipeline")) == target:
                        row["allocated_s"] = round(time.time() - t_patch, 4)
                        break
                    if time.time() - t_patch > 60:
                        break
                while time.time() - t_patch < 60:
                    if cgroup_quota(pod) == target:
                        row["cgroup_s"] = round(time.time() - t_patch, 4)
                        break
            else:
                while time.time() - t_patch < 30:
                    p = core.read_namespaced_pod(pod, "pipeline")
                    c = next((c for c in p.status.conditions or [] if c.type == "PodResizePending"), None)
                    if c:
                        row.update(pending_reason=c.reason, pending_message=c.message,
                                   pending_s=round(time.time() - t_patch, 4))
                        break
                    time.sleep(0.05)
            p = wait_pod_done(core, pod)
            tel = [json.loads(x) for x in core.read_namespaced_pod_log(pod, "pipeline").splitlines()
                   if x.startswith('{"telemetry"')]
            bench = next((t for t in tel if t["telemetry"] == "bench"), None)
            thr = next((t for t in tel if t["telemetry"] == "threads"), None)
            row.update(restarts=p.status.container_statuses[0].restart_count, job_ok=int(p.status.phase == "Succeeded"))
            if thr:
                row.update(threads_s=round(thr["ts"] - t_patch, 3), threads_step=thr["step"])
            if bench:
                row["ips_before"] = round(step_rate(bench, t_patch - 30, t_patch) or 0, 3)
                if kind == "feasible" and thr:
                    after = step_rate(bench, thr["ts"] + 20, bench["step_ends"][-1])
                    row["ips_after"] = round(after or 0, 3)
                    t = t90(bench, t_patch, after) if after else None
                    row["t90_s"] = round(t, 3) if t is not None else ""
            writer.writerow(row)
            out.flush()
            print(row, flush=True)
    finally:
        out.close()
        wait_no_running_job(batch)
        set_vresize_label("on")
        set_env(custom, {"BENCH_MAX_STEPS": 0})
        run.close()


X7_COLUMNS = ["condition", "rep", "pod", "start_cores", "controller", "job_ok", "job_s", "train_s", "train_phase_s",
              "reserved_core_s", "reserved_core_s_train", "used_core_s", "resizes", "stop_reason", "final_cores",
              "cpu_timeline", "static_test_accuracy"]


def x7_conditions(a):
    smax = a.cpu_max
    svpa = None
    if a.vpa_json:
        svpa = json.loads(Path(a.vpa_json).read_text())["cpu"]["s_vpa_cores"]
    table = {"S2": (2, False), "Smax": (smax, False), "C1": (1, True), "C2": (2, True)}  # Svpa: only with --vpa-json
    if svpa:
        table["Svpa"] = (svpa, False)
    return table


def used_core_seconds(pod, t_end, duration_s):
    q = (f'max_over_time(container_cpu_usage_seconds_total{{namespace="pipeline",pod="{pod}",container=""}}[{int(duration_s) + 60}s])'
         f' - min_over_time(container_cpu_usage_seconds_total{{namespace="pipeline",pod="{pod}",container=""}}[{int(duration_s) + 60}s])')
    url = "http://localhost:9090/api/v1/query?" + urllib.parse.urlencode({"query": q, "time": t_end + 30})
    res = json.load(urllib.request.urlopen(url, timeout=30))["data"]["result"]
    return float(res[0]["value"][1]) if res else None


def x7(a):
    """Controller vs static sizing on full Jobs (plan-vertical-resize X7). C* need vresizer in VRESIZE_MODE=step.
    Conditions are interleaved per repetition; SKIP_DEPLOY=1 keeps the lineage and the ISVC untouched."""
    core, batch, custom = kube()
    table = x7_conditions(a)
    conditions = [c for c in a.conditions.split(",")]
    run = Campaign("x7")
    (run.dir / "conditions.json").write_text(json.dumps({c: table[c] for c in conditions}, indent=2))
    out = open(run.dir / "x7.csv", "w", newline="")
    writer = csv.DictWriter(out, X7_COLUMNS)
    writer.writeheader()
    try:
        for rep in range(a.reps):
            for cond in conditions:
                cores, controller = table[cond]
                wait_no_running_job(batch)
                set_cpu(cores)
                set_vresize_label("on" if controller else "off")
                set_env(custom, {"TORCH_THREADS": "auto", "BENCH_MAX_STEPS": 0, "SKIP_DEPLOY": 1, "EVAL_STATIC": 0})
                run.mark(f"rep {rep}", cond)
                t0 = time.time()
                pod, _ = start_job(core, batch, f"x7-{cond}")
                timeline = []  # (t, allocated cpu), integrated as a step function

                def poll(p):
                    c = allocated_cpu(p)
                    if c is not None and (not timeline or timeline[-1][1] != c):
                        timeline.append((time.time(), c))

                p = wait_pod_done(core, pod, every=poll)
                t_end = time.time()
                started = p.status.container_statuses[0].state.terminated.started_at.timestamp()
                finished = p.status.container_statuses[0].state.terminated.finished_at.timestamp()
                tel = [json.loads(x) for x in core.read_namespaced_pod_log(pod, "pipeline").splitlines()
                       if x.startswith('{"telemetry"')]
                train = next((t for t in tel if t["telemetry"] == "phase" and t["phase"] == "train"), None)
                result = next((json.loads(x) for x in core.read_namespaced_pod_log(pod, "pipeline").splitlines()
                               if x.startswith('{"skip_deploy"')), {})

                def integral(t_from, t_to):
                    total, pts = 0.0, [(t_from, timeline[0][1] if timeline else cores)] + \
                        [(t, c) for t, c in timeline if t_from < t < t_to] + [(t_to, None)]
                    for (ta, ca), (tb, _) in zip(pts, pts[1:]):
                        total += ca * (tb - ta)
                    return total

                ann = p.metadata.annotations or {}
                row = dict(condition=cond, rep=rep, pod=pod, start_cores=cores, controller=int(controller),
                           job_ok=int(p.status.phase == "Succeeded"), job_s=round(t_end - t0, 1),
                           train_s=round(finished - started, 1),
                           train_phase_s=round(train["end"] - train["start"], 1) if train else "",
                           reserved_core_s=round(integral(started, finished), 1),
                           reserved_core_s_train=round(integral(train["start"], train["end"]), 1) if train else "",
                           used_core_s=round(used_core_seconds(pod, t_end, finished - started) or 0, 1),
                           resizes=int(ann.get("thesis.agh/resize-count", 0)),
                           # not_starved: the controller never stopped, the alert just did not fire again
                           stop_reason=ann.get("thesis.agh/vresize-stopped", "not_starved" if controller else ""),
                           final_cores=timeline[-1][1] if timeline else cores,
                           cpu_timeline=" ".join(f"{t - started:.0f}s:{c:g}" for t, c in timeline),
                           static_test_accuracy=result.get("static_test_accuracy", ""))
                writer.writerow(row)
                out.flush()
                print(row, flush=True)
    finally:
        out.close()
        wait_no_running_job(batch)
        set_cpu(2)
        set_vresize_label("on")
        set_env(custom, {"SKIP_DEPLOY": 0, "EVAL_STATIC": 1})
        run.close()


def warmup(_):
    core, batch, custom = kube()
    target = serving_target()
    print("throwaway request:", call(target, request_body())["status"])
    set_bench_steps(custom, 1)
    try:
        print("throwaway bench Job:", bench_job(core, batch))
    finally:
        set_bench_steps(custom, 0)


W_COLUMNS = ["rep", "t_last_response", "t_terminating", "t_gone", "w_terminating_s", "w_gone_s", "window"]


def measure_w(a):
    """W of P_cold = exp(-lambda*W): from the last response until the predictor pod leaves the endpoints
    (deletionTimestamp set). t_gone (object deleted) is recorded too."""
    core, _, custom = kube()
    run = Campaign("w")
    out = open(run.dir / "w.csv", "w", newline="")
    writer = csv.DictWriter(out, W_COLUMNS)
    writer.writeheader()
    target, body = serving_target(), request_body(16)
    window = isvc_annotation(custom, "window")
    try:
        for rep in range(a.reps):
            wait_zero_pods(core, timeout_s=900)
            target.conn = None
            t_last = call(target, body)["t_recv"]
            t_term = None
            while True:
                pods = core.list_namespaced_pod("models", label_selector=ISVC_PODS).items
                if t_term is None and any(p.metadata.deletion_timestamp for p in pods):
                    t_term = time.time()
                if not pods:
                    t_gone = time.time()
                    break
                time.sleep(0.2)
            row = dict(rep=rep, t_last_response=t_last, t_terminating=round(t_term or t_gone, 3),
                       t_gone=round(t_gone, 3), w_terminating_s=round((t_term or t_gone) - t_last, 2),
                       w_gone_s=round(t_gone - t_last, 2), window=window)
            writer.writerow(row)
            out.flush()
            print(row, flush=True)
    finally:
        out.close()
        run.close()


def isvc_annotation(custom, key):
    isvc = custom.get_namespaced_custom_object("serving.kserve.io", "v1beta1", "models", "inferenceservices", "eurosat")
    return isvc["metadata"].get("annotations", {}).get(f"autoscaling.knative.dev/{key}", "")


def idle_problems(core, batch):
    from driver import Cluster
    problems = []
    if pods := core.list_namespaced_pod("models", label_selector=ISVC_PODS).items:
        problems.append(f"{len(pods)} predictor pod(s) up")
    if any(j.status.active for j in batch.list_namespaced_job("pipeline", label_selector=TRAIN_JOBS).items):
        problems.append("a training Job is running")
    if n := Cluster().queued_messages():
        problems.append(f"{n} message(s) in eurosat-retrain")
    return problems


def idle_check(a):
    core, batch, _ = kube()
    t0 = time.time()
    while problems := idle_problems(core, batch):
        if time.time() - t0 > a.wait_s:
            raise SystemExit("not idle: " + "; ".join(problems))
        time.sleep(2)
    print("idle: zero predictor pods, no training Job, empty retrain queue")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("x1")
    p.add_argument("--levels", default="L2,L1,L3", help="interleaved per repetition, in this order")
    p.add_argument("--batch", type=int, default=16, help="images per request")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--warm", type=int, default=5, help="warm requests per repetition")
    p.set_defaults(fn=x1)
    p = sub.add_parser("x2")
    p.add_argument("--level", choices=["L1", "L2", "WARMPOD"], required=True)
    p.add_argument("--reps", type=int, default=20)
    p.set_defaults(fn=x2)
    p = sub.add_parser("x3")
    p.add_argument("--gaps", default="30,60,90,120,300,600")
    p.add_argument("--reps", type=int, default=10)
    p.set_defaults(fn=x3)
    p = sub.add_parser("x3a")
    p.add_argument("--lw", default="0.25,0.5,1,2,4", help="lambda*W points")
    p.add_argument("--n", type=int, default=60, help="measured requests per point (+1 burn-in)")
    p.add_argument("--w-s", type=float, required=True, help="W measured with measure-w at window 6s")
    p.add_argument("--control-point", type=int, default=0, help="1: also lambda*W=1 at window 60s")
    p.add_argument("--w-control-s", type=float, default=90, help="W measured at window 60s")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=x3a)
    p = sub.add_parser("x3b")
    p.add_argument("--levels", default="1/60,0.1,0.5,1,2,3", help="req/s, up; the way down repeats them reversed")
    p.add_argument("--hold-s", type=float, default=240)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=x3b)
    p = sub.add_parser("x4")
    p.add_argument("--seeds", default="0", help="comma-separated, run back to back")
    p.add_argument("--blocks", default="0-20")
    p.set_defaults(fn=x4)
    p = sub.add_parser("x5")
    p.add_argument("--cores", default="1,2,3,4,6,8")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--skip", type=int, default=10, help="warm-up steps left out of images/s")
    p.set_defaults(fn=x5)
    p = sub.add_parser("x6")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--infeasible", type=int, default=3)
    p.add_argument("--to", type=int, default=4)
    p.add_argument("--infeasible-cpu", type=int, default=24, help="above node allocatable (20)")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--before-s", type=float, default=30, help="training time at 2 CPU before the patch")
    p.set_defaults(fn=x6)
    p = sub.add_parser("x7")
    p.add_argument("--conditions", default="S2,Smax,C1,C2")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--cpu-max", type=int, default=int(versions()["VRESIZE_CPU_MAX"]),
                   help="static S-max; default VRESIZE_CPU_MAX from versions.env (X5)")
    p.add_argument("--vpa-json", help="experiments/results/vpa-baseline-*/vpa_baseline.json (adds condition Svpa)")
    p.set_defaults(fn=x7)
    sub.add_parser("warmup").set_defaults(fn=warmup)
    p = sub.add_parser("serving-config")
    p.add_argument("--storage-uri", help="also point the predictor at this model (new revision)")
    p.set_defaults(fn=serving_config)
    p = sub.add_parser("measure-w")
    p.add_argument("--reps", type=int, default=3)
    p.set_defaults(fn=measure_w)
    p = sub.add_parser("idle-check")
    p.add_argument("--wait-s", type=float, default=0, help="keep polling this long before failing")
    p.set_defaults(fn=idle_check)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
