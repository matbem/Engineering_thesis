#!/usr/bin/env python3
"""X2 (E2): training cold start of the ScaledJob with BENCH_MAX_STEPS=1, levels interleaved per repetition.

  L1  trainer image evicted before the retrain message (image pull)
  L2  trainer image cached

x2.csv has one row per Job with the trainer's own stamps; the gateway adds phases.csv: one row per pod start
with level, rep and the seconds of each phase from the retrain message to the start of training (message_to_pod,
schedule, image_pull, container_create, runtime_start, imports, to_load_data, load_data, to_train).

Every message is published after a random wait of U(0, pollingInterval): KEDA creates the Job on its next poll, and
without the wait each repetition published a near-constant time after the previous Job, i.e. always at the same
point of the polling cycle (2026-11-09: message_to_pod median 0.64 s in the L2 run, 3.06 s in the L1 run, where
2.5 s is expected). The wait is in x2.csv as jitter_s and is not part of any measured phase.

  .venv/bin/python experiments/x2/run.py [--dry]
"""
import csv
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import gateway  # noqa: E402
from core import (  # noqa: E402
    Campaign, N_PROBES, check_l1_pull, job_telemetry, kube, l1_image, pull_seconds, run_job, set_bench_steps,
)

X2_COLUMNS = ["level", "rep", "pod", "ok", "t_send", "process_start", "imports_done", "load_data_start",
              "load_data_end", "train_start", "t_end", "send_to_process_s", "imports_s", "to_load_data_s",
              "load_data_s", "to_train_s", "send_to_train_s", "pull_s", "jitter_s"]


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


def run(a):
    """Levels interleaved per repetition (as in x1). After an L1 repetition the image is cached again, so the
    next L2 repetition finds it on the node."""
    core, batch, custom = kube()
    levels = a.levels.split(",")
    run = Campaign(f"x2-{'-'.join(levels)}", experiment="x2")
    out = open(run.dir / "x2.csv", "w", newline="")
    writer = csv.DictWriter(out, X2_COLUMNS)
    writer.writeheader()
    poll_s = custom.get_namespaced_custom_object("keda.sh", "v1alpha1", "pipeline", "scaledjobs",
                                                 "eurosat-train")["spec"].get("pollingInterval", 30)
    rng = random.Random(a.seed)
    set_bench_steps(custom, 1)
    try:
        for rep in range(a.reps):
            for level in levels:
                run.mark(f"rep {rep}", level)
                if level == "L1":
                    l1_image("evict", "trainer")
                jitter = rng.uniform(0, poll_s)  # publish at a random point of KEDA's polling cycle
                time.sleep(jitter)
                t_send = time.time()
                job = run_job(core, batch)
                t_end = time.time()
                ok = bool(job.status.succeeded)
                pod, tel = job_telemetry(core, job)
                run.sample(experiment="x2", level=level, rep=rep, kind="cold", t_send=round(t_send, 3),
                           t_recv=round(t_end, 3), status=int(ok), pod=pod.metadata.name)
                row = x2_row(level, rep, pod.metadata.name, ok, t_send, t_end, telemetry_phases(tel))
                row["pull_s"] = pull_seconds(run.dir, "eurosat-trainer", t_send)
                row["jitter_s"] = round(jitter, 3)
                writer.writerow(row)
                out.flush()
                print(row, flush=True)
                check_l1_pull(level, rep, row["pull_s"])
    finally:
        out.close()
        set_bench_steps(custom, 0)
        run.close()


def add_args(p):
    p.add_argument("--levels", default="L2,L1", help="interleaved per repetition, in this order")
    p.add_argument("--reps", type=int, default=N_PROBES)
    p.add_argument("--seed", type=int, default=0, help="of the random wait before each retrain message")


if __name__ == "__main__":
    gateway.main("x2", add_args, run, dry={"reps": 2}, l1=lambda a: "L1" in a.levels.split(","))
