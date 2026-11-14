#!/usr/bin/env python3
"""Measurement campaigns of WS7. Each writes to experiments/<experiment>/results/<id>-<time>/; podwatch.py runs on the same
directory alongside it (done automatically). Needs: source scripts/dev-env.sh

This file is only the command line: each experiment lives in its own directory (xN/run.py + xN/results/), shared helpers in core.py.

  x1 --levels L2,L1,L3 --batch 16   x1.py   E1 serving cold start; levels interleaved per repetition
                     (L1/L2: cold request after scale-to-zero, then warm; L3: minReplicas 1, warm only)
  x2 --level L2|L1|WARMPOD           x2.py   E2 training cold start, BENCH_MAX_STEPS=1 (WARMPOD: exec in a kept pod)
  x3 --gaps 30,60    x3.py   serving: fixed idle gap between requests (superseded by x3a)
  x3a --w-s 36       x3a.py  E3a open-loop Poisson points lambda*W in {0.25..4}, minReplicas 0, + --control-point
  x3b                x3b.py  E3b open-loop staircase of rates up and down, 0 -> N -> 0 pods
  x4 --seeds 0,1,2   x4.py   E5 end-to-end drift scenario through driver.py, seeds back to back
  x5 --cores 1,2,4   x5.py   training: CPU scaling curve, fixed threads = cores, BENCH_MAX_STEPS bench Jobs
  x6                 x6.py   training: in-place resize 2 -> 4 during a bench Job (latency chain) + infeasible requests
  x7 --conditions S2,Smax,C2   x7.py   training: controller vs static sizing, full Jobs with SKIP_DEPLOY=1
  warmup             ops.py  one throwaway request and bench Job
  serving-config     ops.py  apply KNATIVE_TARGET / KNATIVE_WINDOW / PREDICTOR_MAX_REPLICAS (versions.env) to the ISVC
  measure-w          ops.py  W = last response -> predictor pod terminating, repeated (CP0.2, E3a --w-s)
  idle-check         ops.py  exit 1 unless: zero predictor pods, no running training Job, empty retrain queue

L1 needs experiments/l1_image.sh setup first, and the images referenced from localhost:5000.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib  # noqa: E402

import ops  # noqa: E402

EXPERIMENTS = [importlib.import_module(f"{x}.run") for x in ("x1", "x2", "x3", "x3a", "x3b", "x4", "x5", "x6", "x7")] + [ops]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for module in EXPERIMENTS:
        module.add_parser(sub)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
