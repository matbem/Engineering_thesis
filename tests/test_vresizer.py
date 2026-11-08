import importlib.util
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from conftest import ROOT

_spec = importlib.util.spec_from_file_location("vresizer_app", ROOT / "vresizer/app.py")
vr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vr)

CFG = vr.Config(cooldown_s=120, min_gain=0.10, step_cores=1, step_mode="add", cpu_max=8)
NOW = 10_000.0


def state(**kw):
    base = dict(now=NOW, phase="Running", labels={vr.LABEL: "on"}, annotations={}, conditions=(), cpu=2.0,
                ips_now=7.0, node_free=10.0, headroom=1.5)
    return vr.State(**{**base, **kw})


def after_step(ips_before, ts=NOW - 130, count=1):
    return {vr.A_TS: str(ts), vr.A_IPS: str(ips_before), vr.A_COUNT: str(count)}


def test_first_step_adds_one_core_and_records_baseline():
    d = vr.decide(state(), CFG)
    assert (d.action, d.reason, d.cpu_from, d.cpu_to) == ("resize", "step", 2.0, 3)
    assert d.annotations == {vr.A_TS: f"{NOW:.3f}", vr.A_IPS: "7.0000", vr.A_COUNT: "1"}


def test_integer_cores_from_fractional_start():
    assert vr.decide(state(cpu=1.5), CFG).cpu_to == 2


def test_mult_mode():
    cfg = vr.Config(cooldown_s=120, min_gain=0.1, step_cores=1, step_mode="mult", cpu_max=8)
    assert vr.decide(state(cpu=2.0), cfg).cpu_to == 3
    assert vr.decide(state(cpu=4.0), cfg).cpu_to == 6
    assert vr.decide(state(cpu=1.0), cfg).cpu_to == 2  # ceil(1.5)


def test_cooldown():
    d = vr.decide(state(annotations=after_step(5.0, ts=NOW - 60)), CFG)
    assert (d.action, d.reason) == ("skip", "cooldown")
    assert not d.annotations


def test_gain_continues():
    d = vr.decide(state(cpu=3.0, ips_now=9.0, annotations=after_step(7.0)), CFG)
    assert (d.action, d.cpu_to) == ("resize", 4)
    assert d.gain == pytest.approx(9 / 7 - 1)
    assert d.annotations[vr.A_COUNT] == "2"
    assert d.annotations[vr.A_IPS] == "9.0000"


def test_plateau_stops():
    d = vr.decide(state(cpu=4.0, ips_now=10.5, annotations=after_step(10.0)), CFG)
    assert (d.action, d.reason) == ("stop", "plateau")
    assert d.annotations == {vr.A_STOP: "plateau"}
    assert d.gain == pytest.approx(0.05)


def test_stopped_pod_is_left_alone():
    d = vr.decide(state(annotations={vr.A_STOP: "plateau"}), CFG)
    assert (d.action, d.reason) == ("skip", "stopped")


def test_cpu_max_cap():
    cfg = vr.Config(cooldown_s=120, min_gain=0.1, step_cores=1, step_mode="add", cpu_max=4)
    assert vr.decide(state(cpu=4.0, ips_now=9.0, annotations=after_step(7.0)), cfg).reason == "max"
    mult = vr.Config(cooldown_s=120, min_gain=0.1, step_cores=1, step_mode="mult", cpu_max=5)
    assert vr.decide(state(cpu=4.0), mult).cpu_to == 5  # ceil(6) clipped to CPU_MAX


def test_capacity_cap_keeps_inference_headroom():
    # 2.4 free, 1.5 headroom -> 0.9 spare -> no whole core fits
    d = vr.decide(state(node_free=2.4, headroom=1.5), CFG)
    assert (d.action, d.reason) == ("stop", "capacity")
    assert d.annotations == {vr.A_STOP: "capacity"}
    # 3.5 free -> 2 spare cores; STEP_CORES=3 is clipped to +2
    cfg = vr.Config(cooldown_s=120, min_gain=0.1, step_cores=3, step_mode="add", cpu_max=8)
    assert vr.decide(state(node_free=3.5, headroom=1.5), cfg).cpu_to == 4


@pytest.mark.parametrize("cond", ["PodResizePending", "PodResizeInProgress"])
def test_pending_resize_skips(cond):
    assert vr.decide(state(conditions=(cond,)), CFG).reason == "resize_pending"


def test_missing_label():
    assert vr.decide(state(labels={}), CFG).reason == "no_label"
    assert vr.decide(state(labels={vr.LABEL: "off"}), CFG).reason == "no_label"


def test_not_running():
    assert vr.decide(state(phase="Succeeded"), CFG).reason == "not_running"


def test_no_throughput_sample():
    assert vr.decide(state(ips_now=None), CFG).reason == "no_throughput"


# --- I/O helpers and the webhook, with a mocked API --------------------------------------------------

def pod(name="eurosat-train-x", cpu_req="2", allocated=None, labels=None, annotations=None, phase="Running",
        init=None, node="thesis"):
    ctr = NS(name="train", resources=NS(requests={"cpu": cpu_req, "memory": "4Gi"}))
    return NS(
        metadata=NS(name=name, labels=labels if labels is not None else {vr.LABEL: "on"}, annotations=annotations or {}),
        spec=NS(containers=[ctr], init_containers=init, overhead=None, node_name=node),
        status=NS(phase=phase, conditions=[], container_statuses=[
            NS(name="train", allocated_resources={"cpu": allocated} if allocated else None)]))


def test_container_cpu_prefers_allocated():
    assert vr.container_cpu(pod(cpu_req="4", allocated="2"), "train") == 2.0  # resize not yet granted
    assert vr.container_cpu(pod(cpu_req="500m"), "train") == 0.5


def test_pod_request_counts_init_containers():
    init = [NS(resources=NS(requests={"cpu": "3"}))]
    assert vr.pod_request(pod(cpu_req="1", init=init)) == 3.0
    assert vr.pod_request(pod(cpu_req="2", init=init[:0])) == 2.0


@pytest.fixture
def cluster(monkeypatch):
    core, custom = MagicMock(), MagicMock()
    trainer = pod()
    core.read_namespaced_pod.return_value = trainer
    core.read_node.return_value = NS(status=NS(allocatable={"cpu": "20"}))
    core.list_pod_for_all_namespaces.return_value = NS(items=[trainer, pod(name="other", cpu_req="3300m"),
                                                              pod(name="done", cpu_req="8", phase="Succeeded")])
    custom.get_namespaced_custom_object.return_value = {"spec": {"predictor": {
        "maxReplicas": 3, "model": {"resources": {"requests": {"cpu": "500m"}}}}}}
    monkeypatch.setattr(vr, "_api", (core, custom))
    monkeypatch.setattr(vr, "query_ips", lambda name: 7.0)
    monkeypatch.delenv("INFERENCE_HEADROOM_CPU", raising=False)
    return core


ALERT = {"status": "firing", "labels": {"alertname": "TrainerCpuStarved", "namespace": "pipeline",
                                        "pod": "eurosat-train-x"}, "startsAt": "2026-11-07T00:00:00Z"}


def test_step_mode_patches_requests_and_limits_strategic(cluster, monkeypatch):
    monkeypatch.setattr(vr, "MODE", "step")
    d = vr.handle(ALERT, CFG)
    assert (d.action, d.cpu_to) == ("resize", 3)
    args, kwargs = cluster.patch_namespaced_pod_resize.call_args
    assert args[:2] == ("eurosat-train-x", "pipeline")
    assert args[2] == {"spec": {"containers": [{"name": "train", "resources": {
        "requests": {"cpu": "3"}, "limits": {"cpu": "3"}}}]}}  # memory untouched
    assert kwargs["_content_type"] == "application/strategic-merge-patch+json"
    assert cluster.patch_namespaced_pod.call_args.args[2]["metadata"]["annotations"][vr.A_COUNT] == "1"


def test_node_free_excludes_finished_pods(cluster):
    assert vr.node_free(cluster, "thesis") == pytest.approx(20 - 2 - 3.3)


def test_dry_run_patches_nothing(cluster, monkeypatch):
    monkeypatch.setattr(vr, "MODE", "off")
    assert vr.handle(ALERT, CFG).action == "resize"
    cluster.patch_namespaced_pod_resize.assert_not_called()
    cluster.patch_namespaced_pod.assert_not_called()


@pytest.mark.parametrize("alert", [
    {**ALERT, "status": "resolved"},
    {**ALERT, "labels": {**ALERT["labels"], "alertname": "TrainerMemoryHigh"}},
    {**ALERT, "labels": {**ALERT["labels"], "namespace": "models"}},
    {**ALERT, "labels": {"alertname": "TrainerCpuStarved"}},
])
def test_ignored_alerts(cluster, alert):
    assert vr.handle(alert, CFG) is None
    cluster.read_namespaced_pod.assert_not_called()


def test_webhook_endpoint(cluster, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(vr, "MODE", "off")
    r = TestClient(vr.app).post("/alert", json={"version": "4", "alerts": [ALERT, {**ALERT, "status": "resolved"}]})
    assert r.status_code == 200
    assert r.json() == {"results": [{"action": "resize", "reason": "step"}, None]}
