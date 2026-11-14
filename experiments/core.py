"""Shared utilities of the measurement campaigns (WS7): result directory (Campaign), cluster access, serving
and training helpers. Every experiment module (x1.py ... x7.py, ops.py) imports from here; nothing here knows an
experiment."""
import base64
import csv
import json
import re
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


def results_dir(group):
    """experiments/<group>/results: the records of one experiment live next to its code."""
    return ROOT / "experiments" / group / "results"


class Campaign:
    """One result directory (experiments/<group>/results/<run_id>, group = the experiment unless given): podwatch alongside, samples.csv, run.json (t_start, t_end, Grafana links) and a
    Grafana annotation at start and end (tags: experiment, run_id, condition)."""

    def __init__(self, name, columns=COLUMNS, experiment=None, group=None):
        self.run_id = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.experiment = experiment or name.split("-")[0]
        self.dir = results_dir(group or self.experiment) / self.run_id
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


def call(target, body):
    status, _, t_send, t_recv, latency_ms = target.post(body, 300)
    return dict(t_send=round(t_send, 3), t_recv=round(t_recv, 3), latency_ms=round(latency_ms, 3), status=status)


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


LOAD_COLUMNS = loadgen.COLUMNS + ["point", "lw", "w_s", "window", "run", "direction"]


def load(run, target, body, segments, seed):
    loadgen.run((target.ip, target.port, target.host), body, segments, seed, lambda row: run.sample(**row))


def set_vresize_label(value):
    """Opt-in label of the controller on the Job template ("on" / "off")."""
    sh("kubectl", "-n", "pipeline", "patch", "scaledjob", "eurosat-train", "--type", "json", "-p", json.dumps(
        [{"op": "add", "path": "/spec/jobTargetRef/template/metadata/labels/thesis.agh~1vresize", "value": value}]))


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


def isvc_annotation(custom, key):
    isvc = custom.get_namespaced_custom_object("serving.kserve.io", "v1beta1", "models", "inferenceservices", "eurosat")
    return isvc["metadata"].get("annotations", {}).get(f"autoscaling.knative.dev/{key}", "")
