"""Training: CPU scaling curve, fixed threads = cores, BENCH_MAX_STEPS bench Jobs (plan-vertical-resize VR1).
"""
import csv
import time

from core import (
    Campaign, job_telemetry, kube, run_job, set_cpu, set_env, wait_no_running_job,
)


def window_ips(bench, first, last):
    """Images/s over steps first..last (1-based, inclusive): (last - first + 1) batches."""
    ends = bench["step_ends"]
    return bench["batch_size"] * (last - first + 1) / (ends[last - 1] - ends[first - 2])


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


def add_parser(sub):
    p = sub.add_parser("x5")
    p.add_argument("--cores", default="1,2,3,4,6,8")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--skip", type=int, default=10, help="warm-up steps left out of images/s")
    p.set_defaults(fn=x5)
