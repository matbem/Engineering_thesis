#!/usr/bin/env python3
"""W of P_cold = exp(-lambda*W): from the last response until the predictor pod leaves the endpoints
(deletionTimestamp set), repeated. t_gone (object deleted) is recorded too. The median goes into versions.env
as E3A_W_S (at KNATIVE_WINDOW) or E3A_W_CONTROL_S (at window 60s).

  .venv/bin/python experiments/x3a/measure_w.py [--reps 3]      -> experiments/x3a/results/w-<time>/w.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from core import (  # noqa: E402
    Campaign, ISVC_PODS, call, isvc_annotation, kube, request_body, serving_target, wait_zero_pods,
)

W_COLUMNS = ["rep", "t_last_response", "t_terminating", "t_gone", "w_terminating_s", "w_gone_s", "window"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    core, _, custom = kube()
    run = Campaign("w", group="x3a")
    out = open(run.dir / "w.csv", "w", newline="")
    writer = csv.DictWriter(out, W_COLUMNS)
    writer.writeheader()
    target, body = serving_target(), request_body(16)
    window = isvc_annotation(custom, "window")
    try:
        for rep in range(a.reps):
            wait_zero_pods(core, timeout_s=900)
            target.conn = None
            t_last = call(target, body)["t_recv"]
            t_term = None
            while True:
                pods = core.list_namespaced_pod("models", label_selector=ISVC_PODS).items
                if t_term is None and any(p.metadata.deletion_timestamp for p in pods):
                    t_term = time.time()
                if not pods:
                    t_gone = time.time()
                    break
                time.sleep(0.2)
            row = dict(rep=rep, t_last_response=t_last, t_terminating=round(t_term or t_gone, 3),
                       t_gone=round(t_gone, 3), w_terminating_s=round((t_term or t_gone) - t_last, 2),
                       w_gone_s=round(t_gone - t_last, 2), window=window)
            writer.writerow(row)
            out.flush()
            print(row, flush=True)
    finally:
        out.close()
        run.close()


if __name__ == "__main__":
    main()
