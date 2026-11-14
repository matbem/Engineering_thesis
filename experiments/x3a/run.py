"""E3a: open-loop Poisson points lambda*W in {0.25..4}, minReplicas 0, plus an optional control point.
"""
import json
import random

from core import (
    Campaign, LOAD_COLUMNS, kube, load, request_body, serving_target, set_isvc_annotations, versions,
    wait_isvc_ready, wait_zero_pods,
)
import loadgen


def x3a(a):
    """Sparse Poisson traffic at lambda*W points, minReplicas 0. Each point starts at zero pods; its first
    request is always cold and flagged burnin=1, and the Poisson arrivals start once it has returned (a pod has
    just become Ready). Points in a seeded random order."""
    core, _, custom = kube()
    run = Campaign("x3a", LOAD_COLUMNS)
    target, body = serving_target(), request_body(16)
    points = [float(x) for x in a.lw.split(",")]
    random.Random(a.seed).shuffle(points)
    window = versions()["KNATIVE_WINDOW"]
    tasks = [(lw, a.w_s, window) for lw in points]
    if a.control_point:
        tasks.append((1.0, a.w_control_s, "60s"))
    (run.dir / "points.json").write_text(json.dumps(tasks))
    current = window
    try:
        for k, (lw, w, win) in enumerate(tasks):
            if win != current:
                set_isvc_annotations(window=win)
                wait_isvc_ready(custom)
                current = win
            wait_zero_pods(core, timeout_s=900)
            run.mark(f"point {k} lw={lw} W={w}s window={win}", f"lw{lw}")
            rate = lw / w
            print(f"point {k}: lambda*W={lw}, W={w} s, window {win}, rate {rate:.4f} req/s, "
                  f"~{(a.n + 1) / rate / 60:.0f} min", flush=True)
            load(run, target, body, [loadgen.Segment(rate, n_requests=a.n + 1, label=f"lw{lw}", burnin=True,
                                                     extra=dict(point=k, lw=lw, w_s=w, window=win))],
                 a.seed * 1000 + k)
        wait_zero_pods(core, timeout_s=900)
    finally:
        if current != window:
            set_isvc_annotations(window=window)
            wait_isvc_ready(custom)
        run.close()


def add_parser(sub):
    p = sub.add_parser("x3a")
    p.add_argument("--lw", default="0.25,0.5,1,2,4", help="lambda*W points")
    p.add_argument("--n", type=int, default=60, help="measured requests per point (+1 burn-in)")
    p.add_argument("--w-s", type=float, required=True, help="W measured with measure-w at window 6s")
    p.add_argument("--control-point", type=int, default=0, help="1: also lambda*W=1 at window 60s")
    p.add_argument("--w-control-s", type=float, default=90, help="W measured at window 60s")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=x3a)
