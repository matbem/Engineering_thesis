#!/usr/bin/env python3
"""Training: controller vs static sizing on full Jobs with SKIP_DEPLOY=1 (plan-vertical-resize X7).

  .venv/bin/python experiments/x7/run.py [--dry]
"""
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import gateway  # noqa: E402
from core import (  # noqa: E402
    Campaign, allocated_cpu, kube, set_cpu, set_env, set_vresize_label, start_job, versions,
    wait_no_running_job, wait_pod_done,
)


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


def run(a):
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


def add_args(p):
    p.add_argument("--conditions", default="S2,Smax,C1,C2")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--cpu-max", type=int, default=int(versions()["VRESIZE_CPU_MAX"]),
                   help="static S-max; default VRESIZE_CPU_MAX from versions.env (X5)")
    p.add_argument("--vpa-json", help="experiments/x7/results/vpa-baseline-*/vpa_baseline.json (adds condition Svpa)")


if __name__ == "__main__":
    gateway.main("x7", add_args, run, dry={'reps': 1})
