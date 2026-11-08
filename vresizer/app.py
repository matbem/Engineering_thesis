"""vresizer: grows the CPU of a running training pod in place when Prometheus says it is CPU-starved.

Alertmanager POSTs firing `TrainerCpuStarved` alerts (CPU usage / limit > 0.9 for 30 s during the
`train` phase, manifests/platform/monitoring/trainer-resize-rules.yaml) to /alert. For each alert the pod
is read, `decide()` picks the next step and the pod is patched through the `resize` subresource
(KEP-1287: no restart, training progress is kept). The trainer re-reads its cgroup quota and raises its
torch threads (training/cgroup.py).

Hill climbing: a step is taken only if the previous one raised images/s by at least MIN_GAIN, so the
controller stops where more cores no longer help. Only CPU, only up, whole cores, requests = limits
(the pod is Guaranteed and QoS cannot change on resize). Every decision is logged as one JSON line.

All state lives in pod annotations, so a restart of this Deployment loses nothing.
"""
import json
import math
import os
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from fastapi import FastAPI
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app

MODE = os.getenv("VRESIZE_MODE", "off")  # off = dry-run: decide and log, never patch
NAMESPACE = os.getenv("TRAINER_NAMESPACE", "pipeline")
CONTAINER = os.getenv("TRAINER_CONTAINER", "train")
ALERT = os.getenv("ALERT_NAME", "TrainerCpuStarved")
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://monitoring-kube-prometheus-prometheus.monitoring.svc:9090")
LABEL, LABEL_VALUE = "thesis.agh/vresize", "on"
A_TS, A_IPS, A_COUNT, A_STOP = ("thesis.agh/last-resize-ts", "thesis.agh/ips-before", "thesis.agh/resize-count",
                                "thesis.agh/vresize-stopped")


@dataclass(frozen=True)
class Config:
    cooldown_s: float = float(os.getenv("COOLDOWN_S", "120"))  # 2 x the 1 m rate window
    min_gain: float = float(os.getenv("MIN_GAIN", "0.10"))
    step_cores: int = int(os.getenv("STEP_CORES", "1"))
    step_mode: str = os.getenv("STEP_MODE", "add")  # add: + STEP_CORES; mult: ceil(cur x 1.5)
    cpu_max: int = int(os.getenv("CPU_MAX", "8"))


@dataclass(frozen=True)
class State:
    """Everything decide() needs, already read from the API server and Prometheus."""
    now: float
    phase: str  # pod phase
    labels: dict
    annotations: dict
    conditions: tuple  # pod condition types with status True
    cpu: float  # current CPU of the trainer container (allocatedResources, else spec)
    ips_now: float | None  # trainer:images_per_second:rate1m, None if Prometheus has no sample
    node_free: float  # node allocatable - sum of requests of non-terminal pods (this one included)
    headroom: float  # CPU kept free for inference scale-up


@dataclass(frozen=True)
class Decision:
    action: str  # resize | skip | stop
    reason: str
    cpu_from: float
    cpu_to: float | None = None
    gain: float | None = None
    annotations: dict = field(default_factory=dict)


def decide(s: State, c: Config) -> Decision:
    def skip(reason, **kw):
        return Decision("skip", reason, s.cpu, **kw)

    def stop(reason, **kw):
        return Decision("stop", reason, s.cpu, annotations={A_STOP: reason}, **kw)

    if s.phase != "Running":
        return skip("not_running")
    if s.labels.get(LABEL) != LABEL_VALUE:
        return skip("no_label")
    if A_STOP in s.annotations:
        return skip("stopped")
    if {"PodResizePending", "PodResizeInProgress"} & set(s.conditions):
        return skip("resize_pending")
    last = float(s.annotations.get(A_TS, 0))
    if last and s.now - last < c.cooldown_s:
        return skip("cooldown")
    if s.ips_now is None:
        return skip("no_throughput")  # nothing to compare the next step with

    gain = None
    if A_IPS in s.annotations:  # hill climbing: did the previous step help?
        gain = s.ips_now / float(s.annotations[A_IPS]) - 1
        if gain < c.min_gain:
            return stop("plateau", gain=gain)

    cur = int(math.floor(s.cpu))
    step = math.ceil(cur * 1.5) if c.step_mode == "mult" else cur + c.step_cores
    fits = cur + math.floor(s.node_free - s.headroom + 1e-9)  # whole cores only
    target = min(step, c.cpu_max, fits)
    if target <= cur:
        return stop("max" if c.cpu_max <= cur else "capacity", gain=gain)
    return Decision("resize", "step", s.cpu, target, gain, {
        A_TS: f"{s.now:.3f}", A_IPS: f"{s.ips_now:.4f}", A_COUNT: str(int(s.annotations.get(A_COUNT, 0)) + 1)})


# --- I/O ---------------------------------------------------------------------------------------------

def parse_cpu(q) -> float:
    q = str(q)
    return float(q[:-1]) / 1000 if q.endswith("m") else float(q)


def container_cpu(pod, name=None):
    """Per container: allocatedResources (what kubelet actually granted after a resize), else spec requests.
    status.resources is never updated under cri-dockerd (docs/spikes.md, VR0.1), so it is not used."""
    allocated = {cs.name: (cs.allocated_resources or {}).get("cpu") for cs in pod.status.container_statuses or []}
    out = {}
    for ctr in pod.spec.containers:
        req = ((ctr.resources and ctr.resources.requests) or {}).get("cpu")
        value = allocated.get(ctr.name) or req
        out[ctr.name] = parse_cpu(value) if value else 0.0
    return out[name] if name else out


def pod_request(pod):
    """Scheduler view: max(sum of app containers, largest init container) + pod overhead."""
    app = sum(container_cpu(pod).values())
    init = max([parse_cpu(((c.resources and c.resources.requests) or {}).get("cpu", 0))
                for c in pod.spec.init_containers or []] or [0])
    overhead = parse_cpu((pod.spec.overhead or {}).get("cpu", 0))
    return max(app, init) + overhead


def node_free(core, node_name):
    node = core.read_node(node_name)
    pods = core.list_pod_for_all_namespaces(field_selector=f"spec.nodeName={node_name}").items
    used = sum(pod_request(p) for p in pods if p.status.phase not in ("Succeeded", "Failed"))
    return parse_cpu(node.status.allocatable["cpu"]) - used


def inference_headroom(custom):
    """Predictor CPU request x maxReplicas of the ISVC, unless INFERENCE_HEADROOM_CPU is set."""
    if os.getenv("INFERENCE_HEADROOM_CPU"):
        return float(os.environ["INFERENCE_HEADROOM_CPU"])
    try:
        isvc = custom.get_namespaced_custom_object("serving.kserve.io", "v1beta1", os.getenv("ISVC_NAMESPACE", "models"),
                                                   "inferenceservices", os.getenv("ISVC_NAME", "eurosat"))
        pred = isvc["spec"]["predictor"]
        req = pred["model"]["resources"]["requests"]["cpu"]
        return parse_cpu(req) * int(pred.get("maxReplicas", 1))
    except Exception as e:  # no ISVC yet (fresh lineage): keep the default of the current deployment
        log("headroom_fallback", error=repr(e))
        return float(os.getenv("INFERENCE_HEADROOM_DEFAULT", "1.5"))


def query_ips(pod):
    q = f'trainer:images_per_second:rate1m{{namespace="{NAMESPACE}",pod="{pod}"}}'
    url = f"{PROMETHEUS_URL}/api/v1/query?" + urllib.parse.urlencode({"query": q})
    result = json.load(urllib.request.urlopen(url, timeout=5))["data"]["result"]
    return float(result[0]["value"][1]) if result else None


def patch_cpu(core, pod, cores):
    """Strategic merge patch: a JSON merge patch would replace the containers list and drop memory."""
    q = str(int(cores))
    body = {"spec": {"containers": [{"name": CONTAINER, "resources": {"requests": {"cpu": q}, "limits": {"cpu": q}}}]}}
    core.patch_namespaced_pod_resize(pod, NAMESPACE, body, _content_type="application/strategic-merge-patch+json")


def annotate(core, pod, annotations):
    core.patch_namespaced_pod(pod, NAMESPACE, {"metadata": {"annotations": annotations}})


# --- service -----------------------------------------------------------------------------------------

decisions = Counter("vresizer_decisions", "Decisions per alert", ["action", "reason"])
last_patch = Gauge("vresizer_last_patch_timestamp", "Epoch seconds of the last resize patch", ["pod"])
pod_cpu = Gauge("vresizer_pod_cpu_cores", "CPU of the trainer after the last decision", ["pod"])
patch_seconds = Histogram("vresizer_patch_seconds", "Duration of the resize PATCH call",
                          buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
lock = threading.Lock()  # one decision at a time: two alerts for one pod must not both step
_api = None


def log(event, **fields):
    print(json.dumps({"ts": round(time.time(), 3), "event": event, **fields}), flush=True)


def api():
    global _api
    if _api is None:
        from kubernetes import client, config
        config.load_incluster_config()
        _api = client.CoreV1Api(), client.CustomObjectsApi()
    return _api


def handle(alert, cfg=Config()):
    labels = alert.get("labels", {})
    name = labels.get("pod")
    if alert.get("status") != "firing" or labels.get("alertname") != ALERT or not name:
        return None
    if labels.get("namespace", NAMESPACE) != NAMESPACE:
        return None
    core, custom = api()
    with lock:
        pod = core.read_namespaced_pod(name, NAMESPACE)
        free, headroom = node_free(core, pod.spec.node_name), inference_headroom(custom)
        try:
            ips = query_ips(name)
        except Exception as e:
            log("prometheus_error", pod=name, error=repr(e))
            ips = None
        state = State(now=time.time(), phase=pod.status.phase, labels=pod.metadata.labels or {},
                      annotations=pod.metadata.annotations or {},
                      conditions=tuple(c.type for c in pod.status.conditions or [] if c.status == "True"),
                      cpu=container_cpu(pod, CONTAINER), ips_now=ips, node_free=free, headroom=headroom)
        d = decide(state, cfg)
        patch_s = None
        if MODE == "step" and d.action == "resize":
            t0 = time.time()
            patch_cpu(core, name, d.cpu_to)
            patch_s = time.time() - t0
            patch_seconds.observe(patch_s)
            last_patch.labels(name).set(t0)
        if MODE == "step" and d.annotations:
            annotate(core, name, d.annotations)
        decisions.labels(d.action, d.reason).inc()
        pod_cpu.labels(name).set(d.cpu_to if d.action == "resize" and MODE == "step" else d.cpu_from)
        log("decision", mode=MODE, pod=name, alert_starts_at=alert.get("startsAt"), action=d.action, reason=d.reason,
            cpu_from=d.cpu_from, cpu_to=d.cpu_to, ips_before=state.annotations.get(A_IPS), ips_now=ips,
            gain=None if d.gain is None else round(d.gain, 4), node_free=round(free, 3), headroom=headroom,
            patch_s=None if patch_s is None else round(patch_s, 4))
        return d


app = FastAPI()
app.mount("/metrics", make_asgi_app())


@app.get("/healthz")
def healthz():
    return {"ok": True, "mode": MODE}


@app.post("/alert")Architektura. Czysta funkcja decide(State, Config) -> Decision bez żadnego I/O, testowana jednostkowo. Wokół niej jest cienka warstwa, która czyta poda, węzeł i Prometheusa, a potem patchuje. Cały stan kontrolera trzymam w adnotacjach poda, więc
def alert(payload: dict):
    """Alertmanager webhook (payload version 4). Errors are logged per alert, never returned as 5xx:
    Alertmanager would retry the whole group, and the next repeat_interval is the retry anyway.
    Plain def: FastAPI runs it in a thread, so the blocking API calls do not stall the event loop."""
    results = []
    for a in payload.get("alerts", []):
        try:
            d = handle(a)
            results.append(None if d is None else {"action": d.action, "reason": d.reason})
        except Exception as e:
            log("error", pod=a.get("labels", {}).get("pod"), error=repr(e))
            results.append({"action": "error"})
    return {"results": results}
