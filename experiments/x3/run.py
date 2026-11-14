"""Serving: fixed idle gap between requests (superseded by x3a).
"""
import time

from core import (
    Campaign, call, request_body, serving_target,
)


def x3(a):
    """Training side is not swept: every ScaledJob run is cold, so the gap changes nothing there."""
    run = Campaign("x3")
    target, body = serving_target(), request_body()
    try:
        for gap in (float(g) for g in a.gaps.split(",")):
            for rep in range(a.reps):
                time.sleep(gap)
                target.conn = None
                run.sample(experiment="x3", level="", gap_s=gap, rep=rep, kind="request", **call(target, body))
    finally:
        run.close()


def add_parser(sub):
    p = sub.add_parser("x3")
    p.add_argument("--gaps", default="30,60,90,120,300,600")
    p.add_argument("--reps", type=int, default=10)
    p.set_defaults(fn=x3)
