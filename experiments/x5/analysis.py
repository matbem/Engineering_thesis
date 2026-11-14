#!/usr/bin/env python3
"""X5 CPU scaling curve (plan-vertical-resize VR1): <run>/x5.csv -> summary, Amdahl fit, CPU_MAX.

  S(n) = ips(n) / ips(1)           speed-up over one core, medians over repetitions
  E(n) = S(n) / n                  parallel efficiency
  Amdahl: S(n) = 1 / (f + (1 - f) / n), f = serial fraction, least squares on 1/S - 1/n = f (1 - 1/n)
  marginal gain per core between grid points a < b: (ips(b) / ips(a)) ** (1 / (b - a)) - 1

CPU_MAX = the smallest n whose next core adds < 10% (MIN_GAIN). Writes x5_summary.csv, x5_fit.json and
x5_scaling.png next to x5.csv.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MIN_GAIN = 0.10
INK, MUTED, GRID, SERIES = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def load(run):
    by_cores = defaultdict(list)
    with open(run / "x5.csv") as f:
        for r in csv.DictReader(f):
            if r["job_ok"] == "1" and r["images_per_s"]:
                by_cores[int(r["cores"])].append(float(r["images_per_s"]))
    return dict(sorted(by_cores.items()))


def amdahl_f(n, s):
    a, b = 1 / s - 1 / n, 1 - 1 / n
    mask = b > 0
    return float(np.sum(a[mask] * b[mask]) / np.sum(b[mask] ** 2))


def analyse(by_cores):
    cores = np.array(list(by_cores))
    med = np.array([np.median(v) for v in by_cores.values()])
    if cores[0] != 1:
        raise SystemExit("x5.csv has no successful 1-core run: S(n) is defined against ips(1)")
    s = med / med[0]
    rows, cpu_max = [], int(cores[-1])
    for i, n in enumerate(cores):
        v = np.array(by_cores[n])
        marginal = (med[i + 1] / med[i]) ** (1 / (cores[i + 1] - n)) - 1 if i + 1 < len(cores) else None
        rows.append(dict(cores=int(n), reps=len(v), ips_median=round(float(med[i]), 3), ips_min=round(float(v.min()), 3),
                         ips_max=round(float(v.max()), 3), cv=round(float(v.std(ddof=1) / v.mean()), 4) if len(v) > 1 else "",
                         speedup=round(float(s[i]), 3), efficiency=round(float(s[i] / n), 3),
                         marginal_gain_per_core=None if marginal is None else round(float(marginal), 4)))
    for r in rows:
        if r["marginal_gain_per_core"] is not None and r["marginal_gain_per_core"] < MIN_GAIN:
            cpu_max = r["cores"]
            break
    f = amdahl_f(cores.astype(float), s)
    return rows, dict(serial_fraction=round(f, 4), amdahl_limit=round(1 / f, 2) if f > 0 else None,
                      cpu_max=cpu_max, min_gain=MIN_GAIN, ips_1core=round(float(med[0]), 3),
                      speedup_2_to_4=round(float(med[list(cores).index(4)] / med[list(cores).index(2)]), 3)
                      if {2, 4} <= set(cores) else None)


def plot(run, by_cores, rows, fit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cores = np.array([r["cores"] for r in rows])
    s = np.array([r["speedup"] for r in rows])
    med1 = rows[0]["ips_median"]
    grid = np.linspace(1, cores.max(), 100)
    f = fit["serial_fraction"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xticks(cores)
        ax.set_xlabel("CPU cores (requests = limits = torch threads)", color=INK)
    a1.plot(grid, grid, color=MUTED, linewidth=1, linestyle="--")
    a1.text(grid[-1], grid[-1], " ideal", color=MUTED, va="center")
    a1.plot(grid, 1 / (f + (1 - f) / grid), color=MUTED, linewidth=1)
    a1.text(grid[-1], 1 / (f + (1 - f) / grid[-1]), f" Amdahl f={f:.2f}", color=MUTED, va="center")
    for n, v in by_cores.items():  # every repetition, relative to the 1-core median
        a1.scatter([n] * len(v), np.array(v) / med1, s=10, color=SERIES, alpha=0.35, linewidths=0)
    a1.plot(cores, s, color=SERIES, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
    a1.set_ylabel("speed-up over 1 core (median)", color=INK)
    a1.set_ylim(0, None)
    a1.axvline(fit["cpu_max"], color=MUTED, linewidth=1, linestyle=":")
    a1.text(fit["cpu_max"], 0.3, f" CPU_MAX={fit['cpu_max']}", color=MUTED)
    a2.plot(cores, s / cores, color=SERIES, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
            markeredgewidth=2)
    a2.set_ylabel("parallel efficiency S(n)/n", color=INK)
    a2.set_ylim(0, 1.05)
    for n, e in zip(cores, s / cores):
        a2.annotate(f"{e:.2f}", (n, e), textcoords="offset points", xytext=(0, 9), ha="center", color=INK, fontsize=9)
    fig.suptitle("ResNet-50 fine-tuning on CPU: images/s, steps 11-60, batch 16", color=INK)
    fig.savefig(run / "x5_scaling.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    a = ap.parse_args()
    by_cores = load(a.run)
    rows, fit = analyse(by_cores)
    with open(a.run / "x5_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.run / "x5_fit.json").write_text(json.dumps(fit, indent=2))
    plot(a.run, by_cores, rows, fit)
    for r in rows:
        print(r)
    print(fit)


if __name__ == "__main__":
    main()
