#!/usr/bin/env python3
"""X1 (E1): serving cold start, one run with all three levels interleaved per repetition.

  L1  cold request after scale-to-zero, predictor image evicted first (image pull)
  L2  cold request after scale-to-zero, image cached
  L3  minReplicas 1: first request to the waiting pod (kind l3_first), i.e. the warm start

Every cold / first request is followed by --warm warm requests, so each group has --reps samples (N_PROBES).
samples.csv keeps the pod of every cold / first request; the gateway turns that into phases.csv: one row per
pod start with level, rep and the seconds of each phase (for the per-phase box plots).

  .venv/bin/python experiments/x1/run.py [--dry]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import gateway  # noqa: E402
from core import (  # noqa: E402
    Campaign, N_PROBES, call, check_l1_pull, cold_pod, kube, l1_image, pull_seconds, request_body, serving_target,
    set_min_replicas, wait_isvc_ready, wait_ready_pod, wait_zero_pods,
)


def run(a):
    """Levels interleaved per repetition, so a slow drift of the host spreads over all of them. L3 switches
    minReplicas to 1 and back each time: both switches create a revision; the pod of the first one is the L3
    start (phases.csv start_kind=deploy), the pod of the second is gone again before the next cold request."""
    core, _, custom = kube()
    levels = a.levels.split(",")
    run = Campaign(f"x1-{'-'.join(levels)}-b{a.batch}", experiment="x1")
    target, body = serving_target(), request_body(a.batch)
    common = dict(experiment="x1", batch=a.batch)
    try:
        for rep in range(a.reps):
            for level in levels:
                run.mark(f"rep {rep}", level)
                if level == "L3":
                    set_min_replicas(1)
                    pod = wait_ready_pod(core, custom)
                    target.conn = None
                    run.sample(level=level, rep=rep, kind="l3_first", pod=pod, **common, **call(target, body))
                else:
                    wait_zero_pods(core)
                    if level == "L1":
                        l1_image("evict", "predictor")
                    target.conn = None
                    t_cold = time.time()
                    cold = call(target, body)
                    pull = pull_seconds(run.dir, "eurosat-predictor", t_cold)
                    run.sample(level=level, rep=rep, kind="cold", pull_s=pull, pod=cold_pod(core, t_cold),
                               **common, **cold)
                    check_l1_pull(level, rep, pull)
                for _ in range(a.warm):
                    run.sample(level=level, rep=rep, kind="warm", **common, **call(target, body))
                if level == "L3":
                    set_min_replicas(0)
                    wait_isvc_ready(custom)
        wait_zero_pods(core)
    finally:
        if "L3" in levels:
            set_min_replicas(0)
        run.close()


def add_args(p):
    p.add_argument("--levels", default="L2,L1,L3", help="interleaved per repetition, in this order")
    p.add_argument("--batch", type=int, default=1, help="images per request")
    p.add_argument("--reps", type=int, default=N_PROBES)
    p.add_argument("--warm", type=int, default=1, help="warm requests after each cold / first request")


if __name__ == "__main__":
    gateway.main("x1", add_args, run, dry={"reps": 2}, l1=lambda a: "L1" in a.levels.split(","))
