"""E3b: open-loop staircase of rates up and down, 0 -> N -> 0 pods.
"""
import time
from fractions import Fraction

from core import (
    Campaign, LOAD_COLUMNS, kube, load, request_body, serving_target, wait_zero_pods,
)
import loadgen


def parse_rate(text):
    return float(Fraction(text))


def x3b(a):
    """Staircase of open-loop Poisson rates up and back down, from zero pods, then idle until zero again."""
    core, _, _ = kube()
    run = Campaign("x3b", LOAD_COLUMNS)
    target, body = serving_target(), request_body(16)
    levels = [parse_rate(x) for x in a.levels.split(",")]
    steps = [(r, "up") for r in levels] + [(r, "down") for r in levels[-2::-1]]
    try:
        for r in range(a.runs):
            wait_zero_pods(core, timeout_s=900)
            run.mark(f"run {r}", f"run{r}")
            segments = [loadgen.Segment(rate, duration_s=a.hold_s, label=f"{d}{rate:g}",
                                        extra=dict(run=r, direction=d)) for rate, d in steps]
            load(run, target, body, segments, a.seed * 100 + r)
            t_idle = time.time()
            wait_zero_pods(core, timeout_s=900)
            print(f"run {r}: zero pods {time.time() - t_idle:.0f} s after the last response", flush=True)
    finally:
        run.close()


def add_parser(sub):
    p = sub.add_parser("x3b")
    p.add_argument("--levels", default="1/60,0.1,0.5,1,2,3", help="req/s, up; the way down repeats them reversed")
    p.add_argument("--hold-s", type=float, default=240)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=x3b)
