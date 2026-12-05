#!/usr/bin/env python3
"""Accuracy of a champion under each drift kind and intensity, on the clean test set.

Used to tune data/make_blocks_images.py and data/drift_schedule.yaml so that the drift phases cost
5-15 percentage points of live accuracy. Calibrate each phase on the champion that will meet it: a model
fine-tuned on an earlier drift can be far more sensitive than a clean one.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "data"))
from make_blocks_images import drift  # noqa: E402

KINDS = ("haze", "season", "illum", "blur", "noise")
INTENSITIES = (0.2, 0.4, 0.6, 0.8, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="ONNX of the champion, e.g. trained on block_00")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--t", default=",".join(map(str, INTENSITIES)), help="intensities, comma separated")
    ap.add_argument("--test", default=str(ROOT / "data/eurosat/test_full.npz"))
    ap.add_argument("--base", help="kind:t applied to all images first, e.g. haze:0.8")
    ap.add_argument("--n", type=int, default=1500, help="images per cell, stratified; 0 = whole test set")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "experiments/x4/results/drift_calibration.csv"))
    a = ap.parse_args()
    kinds, intensities = a.kinds.split(","), [float(t) for t in a.t.split(",")]

    d = np.load(a.test)
    x, y = d["x"], d["y"]
    if a.n:
        keep = np.sort(np.random.default_rng(a.seed).permutation(len(y))[:a.n])
        x, y = x[keep], y[keep]
    if a.base:
        kind, t = a.base.split(":")
        x = drift(x, float(t), kind, np.random.default_rng(a.seed))
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])

    def accuracy(images):
        preds = [sess.run(None, {"images": images[i:i + 64].astype(np.float32)})[0].argmax(1)
                 for i in range(0, len(images), 64)]
        return float((np.concatenate(preds) == y).mean())

    clean = accuracy(x)
    print(f"clean: {clean:.4f}  (n={len(y)})")
    print("kind    " + "".join(f"  t={t:<5}" for t in intensities))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "n", "kind", "t", "accuracy", "drop_pp"])
        writer.writerow([Path(a.model).name, len(y), "clean", 0, round(clean, 4), 0])
        for kind in kinds:
            cells = []
            for t in intensities:
                acc = accuracy(drift(x, t, kind, np.random.default_rng(a.seed)))
                writer.writerow([Path(a.model).name, len(y), kind, t, round(acc, 4), round((clean - acc) * 100, 2)])
                f.flush()
                cells.append(acc)
            print(f"{kind:8}" + "".join(f"  {c:.4f} " for c in cells), flush=True)
    print(json.dumps({"written": a.out}))


if __name__ == "__main__":
    main()
