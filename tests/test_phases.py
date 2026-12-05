import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments/lib"))
import phases  # noqa: E402


def run_dir(tmp_path, container_start):
    (tmp_path / "telemetry.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"pod": "p", "telemetry": "process", "process_start": 100.0, "imports_done": 104.0},
        {"pod": "p", "telemetry": "begin", "block": "block_00", "message": {"t_published": 90.0}},
        {"pod": "p", "telemetry": "phase", "phase": "load_data", "start": 104.5, "end": 106.0},
        {"pod": "p", "telemetry": "phase", "phase": "train", "start": 106.1, "end": 200.0}]))
    pods = {"p": {"created": 92.0, "scheduled": 92.1, "container_start": container_start}}
    return phases.training_rows(tmp_path, pods)[0]


def test_late_container_start_is_merged_into_imports(tmp_path):
    row = run_dir(tmp_path, container_start=100.4)
    assert row["runtime_start"] is None and row["runtime_merged"] == 1
    assert row["imports"] == 3.6
    assert row["unaccounted_s"] == 0


def test_container_start_before_process_keeps_runtime_start(tmp_path):
    row = run_dir(tmp_path, container_start=99.0)
    assert row["runtime_start"] == 1.0 and row["imports"] == 4.0 and row["runtime_merged"] == 0


def write_csv(path, rows):
    import csv
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_pull_duration():
    assert phases.pull_duration('Successfully pulled image "x" in 6.2s (6.2s including waiting)') == 6.2
    assert phases.pull_duration('Successfully pulled image "x" in 1m2.5s (1m2.5s including waiting)') == 62.5
    assert phases.pull_duration('Successfully pulled image "x" in 68ms (68ms including waiting)') == 0.068
    assert phases.pull_duration('Container image "x" already present on machine') == 0.0
    assert phases.pull_duration("something else") is None
    queued = 'Successfully pulled image "x" in 19ms (2.195s including waiting). Image size: 5 bytes.'
    assert phases.pull_duration(queued) == 0.019 and phases.pull_wait(queued) == 2.195
    assert phases.pull_wait('Container image "x" already present on machine') == 0.0


def x1_run(tmp_path):
    """One L1 cold start (pod a, 2 s pull), an overshoot pod b for the same request, and the L3 pod c."""
    def ev(t, pod, event, detail="", owner="rev-1", ns="models"):
        return dict(t=t, namespace=ns, pod=pod, owner=owner, event=event, detail=detail)
    events = []
    for pod, t0 in (("a", 100.5), ("b", 100.6)):
        events += [ev(t0, pod, "created"), ev(t0 + 0.1, pod, "scheduled"), ev(t0 + 0.2, pod, "init_start", "storage-initializer"),
                   ev(t0 + 0.7, pod, "init_end", "storage-initializer"),
                   ev(t0 + 2.8, pod, "pulled", 'Successfully pulled image "localhost:5000/thesis/eurosat-predictor:1" in 2s (2s including waiting)', owner=""),
                   ev(t0 + 3.0, pod, "container_start", "kserve-container"), ev(t0 + 3.5, pod, "ready")]
    events += [ev(200.0, "", "revision_created", owner="rev-2"), ev(200.5, "c", "created", owner="rev-2"),
               ev(200.6, "c", "scheduled", owner="rev-2"), ev(200.7, "c", "init_start", "storage-initializer", "rev-2"),
               ev(201.2, "c", "init_end", "storage-initializer", "rev-2"),
               ev(201.3, "c", "pulled", 'Container image "eurosat-predictor:1" already present on machine', owner=""),
               ev(201.4, "c", "container_start", "kserve-container", "rev-2"), ev(202.0, "c", "ready", owner="rev-2")]
    write_csv(tmp_path / "podevents.csv", events)
    sample = dict(experiment="x1", batch=1, status=200, pull_s="")
    write_csv(tmp_path / "samples.csv", [
        dict(sample, level="L1", rep=0, kind="cold", t_send=100.0, t_recv=104.2, latency_ms=4200, pod="a"),
        dict(sample, level="L1", rep=0, kind="warm", t_send=105.0, t_recv=105.1, latency_ms=60, pod=""),
        dict(sample, level="L3", rep=0, kind="l3_first", t_send=203.0, t_recv=203.1, latency_ms=70, pod="c")])
    pods, revisions = phases.read_pods(tmp_path)
    return phases.serving_rows(pods, revisions, phases.read_cold_requests(tmp_path), phases.pod_tags(tmp_path))


def test_x1_rows_carry_level_and_split_the_pull(tmp_path):
    rows = {r["pod"]: r for r in x1_run(tmp_path)}
    a, c = rows["a"], rows["c"]
    assert (a["start_kind"], a["level"], a["rep"]) == ("request", "L1", "0")
    assert a["image_pull"] == 2.0 and a["container_create"] == 0.3  # init_end 101.2 -> container_start 103.5
    assert a["to_pod_created"] == 0.5 and a["ready_to_response"] == 0.2 and a["unaccounted_s"] == 0
    assert (c["start_kind"], c["level"], c["rep"]) == ("deploy", "L3", "0")
    assert c["image_pull"] == 0.0 and c["total_s"] == 2.0
    assert "level" not in rows.get("b", {})  # the overshoot pod is not a measured start


def test_training_rows_carry_level(tmp_path):
    write_csv(tmp_path / "x2.csv", [dict(level="L2", rep=3, pod="p")])
    (tmp_path / "telemetry.jsonl").write_text(json.dumps(
        {"pod": "p", "telemetry": "process", "process_start": 100.0, "imports_done": 104.0}))
    pods = {"p": {"created": 92.0, "scheduled": 92.1, "container_start": 99.0,
                  "pulls": ['Container image "eurosat-trainer:1" already present on machine']}}
    row = phases.training_rows(tmp_path, pods, phases.pod_tags(tmp_path))[0]
    assert (row["level"], row["rep"]) == ("L2", "3")
    assert row["image_pull"] == 0.0 and row["container_create"] == 6.9


def test_transitions_in_one_status_update_are_unresolved():
    got = phases.steps("serving", {"created": 1.0, "scheduled": 1.01, "init_start": 2.0, "init_end": 2.0,
                                   "container_start": 3.0, "ready": 3.5})
    assert got["storage_initializer"] is None and got["unresolved"] == "storage_initializer"
    assert got["schedule"] == 0.01 and got["model_load_to_ready"] == 0.5


def two_pod_run(ready_a):
    """One cold request (sent 100.0, answered 104.0) for which the autoscaler started pods a (recorded, created first)
    and b (created 80 ms later, Ready at 103.9)."""
    serving = {
        "a": {"namespace": "models", "owner": "rev-1", "created": 100.05, "scheduled": 100.06, "init_start": 100.7,
              "init_end": 101.7, "container_start": 102.8, "ready": ready_a},
        "b": {"namespace": "models", "owner": "rev-1", "created": 100.13, "scheduled": 100.14, "init_start": 100.8,
              "init_end": 101.8, "container_start": 103.8, "ready": 103.9},
    }
    cold = [dict(block="L2", role="b1", t_send=100.0, t_recv=104.0, total=4.0, level="L2", rep="9", pod="a")]
    return [r for r in phases.serving_rows(serving, {}, cold) if r["start_kind"] == "request"]


def test_request_is_attributed_to_the_sibling_ready_first():
    [row] = two_pod_run(ready_a=109.9)  # a became Ready 5.9 s after the response: b served it
    assert row["pod"] == "b" and row["reattributed_from"] == "a"
    assert (row["level"], row["rep"]) == ("L2", "9")
    assert row["ready_to_response"] == 0.1 and row["unaccounted_s"] == 0


def test_recorded_pod_ready_slightly_after_the_response_is_kept():
    [row] = two_pod_run(ready_a=104.2)  # within READY_SLACK_S: probe lag of the pod that served, keep it
    assert row["pod"] == "a" and "reattributed_from" not in row
    assert row["ready_to_response"] == -0.2
