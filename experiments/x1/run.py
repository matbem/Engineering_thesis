"""E1: serving cold start, levels L1/L2/L3 interleaved per repetition (L1/L2: cold request after scale-to-zero,
then warm; L3: minReplicas 1, warm only). L1 needs experiments/l1_image.sh setup first.
"""
import subprocess
import time

from core import (
    Campaign, ROOT, call, check_l1_pull, kube, pull_seconds, request_body, serving_target, set_min_replicas,
    wait_isvc_ready, wait_ready_pod, wait_zero_pods,
)


def x1(a):
    """Levels interleaved per repetition, so a slow drift of the host spreads over all of them. L3 switches
    minReplicas to 1 and back each time: both switches create a revision, its deploy-time pod shows up in
    podevents (phases.py start_kind=deploy) and is gone again before the next cold request."""
    core, _, custom = kube()
    levels = a.levels.split(",")
    run = Campaign(f"x1-{'-'.join(levels)}-b{a.batch}", experiment="x1")
    target, body = serving_target(), request_body(a.batch)
    common = dict(experiment="x1", batch=a.batch, gap_s="")
    try:
        for rep in range(a.reps):
            for level in levels:
                run.mark(f"rep {rep}", level)
                if level == "L3":
                    set_min_replicas(1)
                    wait_ready_pod(core, custom)
                    target.conn = None
                    run.sample(level=level, rep=rep, kind="l3_first", **common, **call(target, body))
                    for _ in range(a.warm):
                        run.sample(level=level, rep=rep, kind="warm", **common, **call(target, body))
                    set_min_replicas(0)
                    wait_isvc_ready(custom)
                    continue
                wait_zero_pods(core)
                if level == "L1":
                    subprocess.run([str(ROOT / "experiments/l1_image.sh"), "evict", "predictor"], check=True)
                target.conn = None
                t_cold = time.time()
                cold = call(target, body)
                pull = pull_seconds(run.dir, "eurosat-predictor", t_cold)
                run.sample(level=level, rep=rep, kind="cold", pull_s=pull, **common, **cold)
                check_l1_pull(level, rep, pull)
                for _ in range(a.warm):
                    run.sample(level=level, rep=rep, kind="warm", **common, **call(target, body))
        wait_zero_pods(core)
    finally:
        if "L3" in levels:
            set_min_replicas(0)
        run.close()


def add_parser(sub):
    p = sub.add_parser("x1")
    p.add_argument("--levels", default="L2,L1,L3", help="interleaved per repetition, in this order")
    p.add_argument("--batch", type=int, default=16, help="images per request")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--warm", type=int, default=5, help="warm requests per repetition")
    p.set_defaults(fn=x1)
