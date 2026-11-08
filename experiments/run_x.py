#!/usr/bin/env python3
"""Measurement campaigns of WS7. Each writes to experiments/results/<id>-<time>/; run podwatch.py on the
same directory alongside it (done here automatically). Needs: source scripts/dev-env.sh

  x1 --level L2      serving: cold request after scale-to-zero, then warm requests
  x1 --level L3      serving: minReplicas 1, warm requests only
  x2 --level L2      training: ScaledJob cold start with BENCH_MAX_STEPS=1
  x3 --gaps 30,60    serving: fixed idle gap between requests (cold fraction vs reserved resources)
  x4 --seed 0        end-to-end drift scenario through driver.py
  x5 --cores 1,2,4   training: CPU scaling curve, fixed threads = cores, BENCH_MAX_STEPS bench Jobs
  x6                 training: in-place resize 2 -> 4 during a bench Job (latency chain) + infeasible requests
  x7 --conditions S2,Smax,C2   training: controller vs static sizing, full Jobs with SKIP_DEPLOY=1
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
import urllib.parse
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


def set_cpu(cores, memory="4Gi"):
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


def window_ips(bench, first, last):
    """Images/s over steps first..last (1-based, inclusive): (last - first + 1) batches."""
    ends = bench["step_ends"]
    return bench["batch_size"] * (last - first + 1) / (ends[last - 1] - ends[first - 2])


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
    table = {"S2": (2, False), "Smax": (smax, False), "C1": (1, True), "C2": (2, True)}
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
                set_env(custom, {"TORCH_THREADS": "auto", "BENCH_MAX_STEPS": 0, "SKIP_DEPLOY": 1})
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
                           stop_reason=ann.get("thesis.agh/vresize-stopped", ""),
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
        set_env(custom, {"SKIP_DEPLOY": 0})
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
    p.add_argument("--cpu-max", type=int, required=True, help="VRESIZE_CPU_MAX from X5 (static S-max)")
    p.add_argument("--vpa-json", help="experiments/results/vpa-baseline-*/vpa_baseline.json (adds condition Svpa)")
    p.set_defaults(fn=x7)
    sub.add_parser("warmup").set_defaults(fn=warmup)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
