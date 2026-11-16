import asyncio
import csv
import random
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments/lib"))
import loadgen  # noqa: E402
import core  # noqa: E402


def test_schedule_count_includes_burnin():
    seg = loadgen.Segment(1.0, n_requests=5, burnin=True)
    offsets, length = loadgen.schedule(seg, random.Random("0-0"))
    assert len(offsets) == 4 and length == offsets[-1] and offsets[0] > 0


class SlowSender:
    async def post(self, body):
        t = time.time()
        await asyncio.sleep(0.3)
        return t, time.time(), 300.0, 200


def test_poisson_arrivals_start_after_the_burnin_response():
    rows = []
    asyncio.run(loadgen.run_profile(SlowSender(), b"", [loadgen.Segment(50.0, n_requests=4, burnin=True)], 0,
                                    rows.append))
    burnin = next(r for r in rows if r["burnin"] == 1)
    rest = [r for r in rows if r["burnin"] == 0]
    assert burnin["seq"] == 0 and len(rest) == 3
    assert all(r["t_send"] >= burnin["t_recv"] for r in rest)


def podevents(tmp_path, rows):
    with open(tmp_path / "podevents.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["t", "namespace", "pod", "owner", "event", "detail"])
        w.writeheader()
        for t, detail in rows:
            w.writerow(dict(t=t, namespace="models", pod="p", owner="", event="pulled", detail=detail))


@pytest.mark.parametrize("detail,expected", [
    ('Successfully pulled image "localhost:5000/thesis/eurosat-predictor:0.4" in 68ms (68ms including waiting)', 0.068),
    ('Successfully pulled image "localhost:5000/thesis/eurosat-predictor:0.4" in 12.5s (13s including waiting)', 12.5),
    ('Successfully pulled image "localhost:5000/thesis/eurosat-predictor:0.4" in 1m2.5s (1m3s including waiting)', 62.5),
    ('Container image "localhost:5000/thesis/eurosat-predictor:0.4" already present on machine', 0.0),
])
def test_pull_seconds(tmp_path, detail, expected):
    podevents(tmp_path, [(100.0, detail), (100.5, 'Container image "kserve/storage-initializer" already present')])
    assert core.pull_seconds(tmp_path, "eurosat-predictor", 99.0, wait_s=0) == expected


def test_pull_seconds_ignores_earlier_events(tmp_path):
    podevents(tmp_path, [(50.0, 'Successfully pulled image "x/eurosat-predictor:0.4" in 9s (9s including waiting)')])
    assert core.pull_seconds(tmp_path, "eurosat-predictor", 99.0, wait_s=0) == ""


def test_l1_guard():
    core.check_l1_pull("L2", 0, 0.0)
    core.check_l1_pull("L1", 0, 7.5)
    with pytest.raises(SystemExit):
        core.check_l1_pull("L1", 0, 0.068)
    with pytest.raises(SystemExit):
        core.check_l1_pull("L1", 0, "")


def _pod_rows(pod, **events):
    return [{"t": str(t), "namespace": "models", "pod": pod, "owner": "r", "event": e, "detail": ""}
            for e, t in events.items()]


def test_ready_intervals_ends_at_terminating():
    rows = _pod_rows("a", ready=10.0, terminating=40.0, not_ready=70.0)
    assert loadgen.ready_intervals(rows) == [(10.0, 40.0)]


def test_ready_intervals_skips_pod_deleted_before_ready():
    rows = _pod_rows("a", ready=10.0, terminating=40.0, not_ready=70.0) + \
        _pod_rows("b", terminating=20.0, ready=20.05, not_ready=50.0)
    assert loadgen.ready_intervals(rows) == [(10.0, 40.0)]
    assert loadgen.cold_flags([30.0], [(10.0, 40.0)]) == [0]
    assert loadgen.cold_flags([45.0], loadgen.ready_intervals(rows)) == [1]


def test_image_problems():
    env = {"TRAINER_IMAGE": "dev.local/thesis/eurosat-trainer:0.8", "PREDICTOR_IMAGE": "dev.local/thesis/eurosat-predictor:0.4"}
    ok = {"trainer: ScaledJob eurosat-train": env["TRAINER_IMAGE"], "predictor: ServingRuntime onnx-lite": env["PREDICTOR_IMAGE"],
          "predictor: revision eurosat-predictor-00165": env["PREDICTOR_IMAGE"]}
    assert core.image_problems(ok, env) == []
    stale = dict(ok, **{"trainer: ScaledJob eurosat-train": "dev.local/thesis/eurosat-trainer:0.4"})  # raw manifest applied
    l1 = dict(ok, **{"predictor: revision eurosat-predictor-00165": "localhost:5000/thesis/eurosat-predictor:0.4"})
    assert len(core.image_problems(stale, env)) == 1 and "eurosat-trainer:0.4" in core.image_problems(stale, env)[0]
    assert len(core.image_problems(l1, env)) == 1 and "revision" in core.image_problems(l1, env)[0]
