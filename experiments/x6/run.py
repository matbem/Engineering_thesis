#!/usr/bin/env python3
"""Training: in-place resize 2 -> 4 during a bench Job (latency chain) plus infeasible requests.

  .venv/bin/python experiments/x6/run.py [--dry]
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import gateway  # noqa: E402
from core import (  # noqa: E402
    Campaign, allocated_cpu, kube, set_cpu, set_env, set_vresize_label, start_job, wait_no_running_job,
    wait_pod_done,
)


def resize(core, pod, cores):
    """Strategic merge patch on pods/<p>/resize (a JSON merge patch drops memory: docs/spikes.md VR0.1)."""
    q = str(cores)
    core.patch_namespaced_pod_resize(pod, "pipeline", {"spec": {"containers": [{"name": "train", "resources": {
        "requests": {"cpu": q}, "limits": {"cpu": q}}}]}}, _content_type="application/strategic-merge-patch+json")


def cgroup_quota(pod):
    out = subprocess.run(["kubectl", "-n", "pipeline", "exec", pod, "--", "cat", "/sys/fs/cgroup/cpu.max"],
                         capture_output=True, text=True, timeout=10).stdout.split()
    return int(out[0]) / int(out[1]) if out and out[0] != "max" else None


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


def run(a):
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


def add_args(p):
    p.add_argument("--reps", type=int, default=5, help="feasible resizes (reported as median)")
    p.add_argument("--infeasible", type=int, default=1)
    p.add_argument("--to", type=int, default=4, help="feasible target; 4 = VRESIZE_CPU_MAX")
    p.add_argument("--infeasible-cpu", type=int, default=24, help="above node allocatable (20)")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--before-s", type=float, default=30, help="training time at 2 CPU before the patch")


if __name__ == "__main__":
    gateway.main("x6", add_args, run, dry={'reps': 1, 'infeasible': 1})
