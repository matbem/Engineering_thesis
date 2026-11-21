#!/usr/bin/env python3
"""Regenerates every figure and table in Results_analysis/ from the raw run directories (runs of 2026-11-16:
x1, x2, x3b, x4, x5, x7).

usage: .venv/bin/python Results_analysis/make_analysis.py [EXPERIMENTS_DIR]

EXPERIMENTS_DIR defaults to the main checkout's experiments (runs: experiments/<xN>/results; the runs are not committed, so they are not
present in a worktree). Outputs: figures/*.png, tables/*.csv, tables/*.md (consumed by results_analysis.md).
"""
import csv
import json
import shutil
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG, TAB = HERE / "figures", HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
EXPERIMENTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/mateusz/Enigneering_thesis/experiments")

RUN_X1 = EXPERIMENTS / "x1/results/x1-L2-L1-L3-b1-20261116-012515"
RUN_X2 = EXPERIMENTS / "x2/results/x2-L2-L1-20261116-142636"
RUN_X3B = EXPERIMENTS / "x3b/results/x3b-20261116-044811"
RUN_X4 = {0: EXPERIMENTS / "x4/results/x4-seed0-20261116-082606", 1: EXPERIMENTS / "x4/results/x4-seed1-20261116-092753",
          2: EXPERIMENTS / "x4/results/x4-seed2-20261116-103017"}
RUN_X5 = EXPERIMENTS / "x5/results/x5-20261116-070049"
RUN_X7 = EXPERIMENTS / "x7/results/x7-20261116-022541"

# Okabe-Ito (colour-blind safe); one colour per level, used everywhere
COL = {"L1": "#D55E00", "L2": "#0072B2", "L3": "#009E73"}
INK, GRID = "#222222", "#DDDDDD"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "axes.titleweight": "bold",
    "axes.titlesize": 11,
})


# ----------------------------------------------------------------------------------------------- statistics
def stats(v):
    v = np.asarray(v, float)
    return dict(n=len(v), median=float(np.median(v)), mean=float(v.mean()),
                sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, p95=float(np.percentile(v, 95)),
                min=float(v.min()), max=float(v.max()))


def table(rows, unit, dec, path_stem, first_col="Group"):
    """rows: [(label, values)] -> writes tables/<stem>.csv and .md, returns the markdown.
    The median is the 50th percentile, so the two share one column."""
    f = lambda x: f"{x:.{dec}f}"  # noqa: E731
    header = [first_col, "n", f"mean [{unit}]", f"median (p50) [{unit}]", f"p95 [{unit}]", f"min – max [{unit}]"]
    body, raw = [], []
    for label, v in rows:
        s = stats(v)
        body.append([label, str(s["n"]), f(s["mean"]), f(s["median"]), f(s["p95"]), f"{f(s['min'])} – {f(s['max'])}"])
        raw.append([label, s["n"], s["mean"], s["median"], s["p95"], s["sd"], s["min"], s["max"]])
    with open(TAB / f"{path_stem}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([first_col, "n", f"mean_{unit}", f"median_p50_{unit}", f"p95_{unit}", f"sd_{unit}", f"min_{unit}",
                    f"max_{unit}"])
        w.writerows(raw)
    md = "| " + " | ".join(header) + " |\n|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|\n"
    md += "\n".join("| " + " | ".join(r) + " |" for r in body) + "\n"
    (TAB / f"{path_stem}.md").write_text(md)
    return md


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def savefig(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- plot helpers
def ecdf(ax, series, log=True):
    for label, v, color, ls in series:
        v = np.sort(np.asarray(v, float))
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=color, ls=ls, lw=1.8,
                label=f"{label} (n={len(v)}, median {np.median(v):.0f} ms)")
    if log:
        ax.set_xscale("log")
    ax.set_xlabel("latency [ms] (log scale)")
    ax.set_ylabel("ECDF")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)  # below: never on a curve


def box(ax, series, log=True, ylabel="latency [ms]", dec=0):
    """series: [(label, values, colour)] -> one box per group: IQR box, median line with its value, whiskers from
    the minimum to the maximum. No single points are drawn."""
    for i, (label, v, color) in enumerate(series):
        v = np.asarray(v, float)
        ax.boxplot(v, positions=[i], widths=0.5, whis=(0, 100), showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor=color, lw=1.4), whiskerprops=dict(color=color),
                   capprops=dict(color=color), medianprops=dict(color=color, lw=2.4))
        ax.annotate(f"{np.median(v):.{dec}f}", (i + 0.3, np.median(v)), fontsize=8.5, va="center", color=color)
    ax.set_xlim(-0.6, len(series) - 0.3)
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([s[0] for s in series], fontsize=9)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="x", visible=False)


def phase_boxes(ax, phases, data, n=None):
    """phases: [(key, label)], data: {level: {key: values}} -> per phase one box per level, side by side, log scale.
    Box = IQR, line = median, whiskers = min – max, no single points. Unresolved phases are not in the data;
    values of 0 s or below (no pull, a negative "Ready → response") cannot be drawn on a log axis and are left out.
    n: {level: starts measured}, shown in the legend; a box drawn from fewer values carries its own n below it.
    Without n the legend shows the largest number of values of any phase."""
    levels = list(data)
    width = 0.8 / len(levels)
    for j, lv in enumerate(levels):
        for i, (key, _) in enumerate(phases):
            v = np.asarray([x for x in data[lv][key] if x > 0], float)
            if not len(v):
                continue
            at = i + (j - (len(levels) - 1) / 2) * width
            ax.boxplot(v, positions=[at], widths=width * 0.85, whis=(0, 100),
                       showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=COL[lv], alpha=0.6, edgecolor=INK, lw=1.0),
                       whiskerprops=dict(color=INK), capprops=dict(color=INK), medianprops=dict(color=INK, lw=1.8))
            if n and len(v) < n[lv]:
                ax.annotate(f"n={len(v)}", (at, v.min() / 1.12), ha="center", va="top", fontsize=7.5, color=INK)
    ax.set_yscale("log")
    ax.set_xlim(-0.6, len(phases) - 0.4)
    ax.set_xticks(range(len(phases)))
    ax.set_xticklabels([label for _, label in phases], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("phase duration [s], log scale (0 s not drawn)")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=COL[lv], alpha=0.6, edgecolor=INK,
                                     label=f"{lv} (n={n[lv] if n else max(len(v) for v in data[lv].values())})")
                       for lv in levels],
              loc="upper right", fontsize=8.5)


def stacked_bars(ax, labels, parts, colors, horizontal=True):
    """parts: [(name, [value per label])] stacked left->right (or bottom->top)."""
    base = np.zeros(len(labels))
    for (name, vals), color in zip(parts, colors):
        vals = np.nan_to_num(np.asarray(vals, float))
        if horizontal:
            ax.barh(labels, vals, left=base, color=color, label=name, edgecolor="white", lw=0.5)
        else:
            ax.bar(labels, vals, bottom=base, color=color, label=name, edgecolor="white", lw=0.5)
        base += vals
    return base


# ----------------------------------------------------------------------------------------------- serving x1
def x1_groups(run, order):
    g = defaultdict(list)
    for r in read(run / "samples.csv"):
        g[(r["level"], r["kind"])].append(float(r["latency_ms"]))
    return {k: g[k] for k in order}


LABEL = {("L1", "cold"): "L1 cold", ("L2", "cold"): "L2 cold", ("L3", "l3_first"): "L3 first request",
         ("L1", "warm"): "L1 warm", ("L2", "warm"): "L2 warm", ("L3", "warm"): "L3 warm"}


X1_PHASES = [("to_pod_created", "request → pod created"), ("schedule", "schedule"),
             ("init_prepare", "init prepare"), ("storage_initializer", "storage-initializer"),
             ("image_pull", "image pull"), ("container_create", "container create"),
             ("model_load_to_ready", "model load → Ready"), ("ready_to_response", "Ready → response")]
PHASE_COL = ["#999999", "#444444", "#56B4E9", "#0072B2", "#E69F00", "#F0E442", "#009E73", "#CCCCCC"]
OTHER_POD = -0.5  # s: "Ready → response" below this means the phases belong to a pod that did not serve the request
X1_REPS = 20  # repetitions of the x1 run (N_PROBES in experiments/lib/core.py): every group and figure has this n


def x1_request_phases(run):
    """{level: [phases.csv row]} of the pods started by a cold request (experiments/lib/phases.py), floats;
    an unresolved phase is None (its time sits in the phase before it)."""
    out = defaultdict(list)
    for r in read(run / "phases.csv"):
        if r["start_kind"] == "request":
            out[r["level"]].append(dict({k: float(r[k]) if r[k] else None for k, _ in X1_PHASES}, rep=int(r["rep"]),
                                        total=float(r["total_s"]), unresolved=r["unresolved"]))
    return out


def section_x1():
    """Serving cold start, batch 1, levels L1 / L2 / L3 interleaved per repetition."""
    order = [("L1", "cold"), ("L2", "cold"), ("L3", "l3_first"), ("L1", "warm"), ("L2", "warm"), ("L3", "warm")]
    g = x1_groups(RUN_X1, order)
    pull = [float(r["pull_s"]) for r in read(RUN_X1 / "samples.csv") if r["level"] == "L1" and r["kind"] == "cold"]
    counts = {f"{lv} {kind}": len(g[(lv, kind)]) for lv, kind in order} | {"L1 pull_s": len(pull)}
    if set(counts.values()) != {X1_REPS}:
        raise SystemExit(f"x1: every group must have n = {X1_REPS}, got {counts}")
    n_label = f"n = {X1_REPS} per level"
    md = table([(LABEL[k], g[k]) for k in order], "ms", 1, "t1_x1_b1_latency")
    md_pull = table([("L1 image pull (pull_s)", pull)], "s", 3, "t4_x1_b1_pull", "Quantity")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ecdf(ax, [(LABEL[("L1", "cold")], g[("L1", "cold")], COL["L1"], "-"),
              (LABEL[("L2", "cold")], g[("L2", "cold")], COL["L2"], "-"),
              (LABEL[("L3", "l3_first")], g[("L3", "l3_first")], COL["L3"], "-"),
              ("warm (L1/L2/L3 pooled)", g[("L1", "warm")] + g[("L2", "warm")] + g[("L3", "warm")], "#666666", "--")])
    ax.set_title(f"Serving cold start, batch 1: latency ECDF (x1-L2-L1-L3-b1, {n_label} and request kind)")
    savefig(fig, "01_x1_b1_latency_ecdf.png")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    box(ax, [(LABEL[k], g[k], COL[k[0]]) for k in order])
    ax.set_title(f"Serving cold start, batch 1: latency by level and request kind (log scale, {n_label} and kind)\n"
                 "box = interquartile range, line = median, whiskers = min – max", fontsize=10.5)
    savefig(fig, "02_x1_b1_latency_box.png")

    ph = x1_request_phases(RUN_X1)
    md_ph = {}
    for lv in ("L1", "L2"):
        # Every cold request must have its phases, attributed to the pod that served it (phases.py): fail rather
        # than draw a figure with fewer than X1_REPS requests.
        other = [r["rep"] for r in ph[lv] if r["ready_to_response"] is not None and r["ready_to_response"] < OTHER_POD]
        if other or len(ph[lv]) != X1_REPS:
            raise SystemExit(f"x1 {lv}: {len(ph[lv])} cold requests in phases.csv (expected {X1_REPS}); "
                             f"reps {other} have Ready → response < {OTHER_POD} s: rerun experiments/lib/phases.py")
        md_ph[lv] = table([(n, [r[k] for r in ph[lv] if r[k] is not None]) for k, n in X1_PHASES] +
                          [("total (client latency)", [r["total"] for r in ph[lv]])],
                          "s", 3, f"t2_x1_b1_cold_phases_{lv.lower()}", "Phase")
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    levels = ["L1", "L2"]
    bar_label = {lv: f"{lv} cold (n={len(ph[lv])})" for lv in levels}
    tot = stacked_bars(ax, list(bar_label.values()),
                       [(n, [np.mean([r[k] or 0 for r in ph[lv]]) for lv in levels]) for k, n in X1_PHASES], PHASE_COL)
    for lv, t in zip(levels, tot):
        ax.annotate(f"mean {t:.2f} s", (t + 0.06, bar_label[lv]), va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(tot) * 1.14)
    ax.set_xlabel("seconds from request sent (mean per phase)")
    ax.set_title(f"Serving cold start, batch 1: mean phase breakdown of the cold request ({n_label})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=8)
    ax.grid(axis="y", visible=False)
    savefig(fig, "03_x1_b1_cold_phases.png")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    phase_boxes(ax, X1_PHASES, {lv: {k: [r[k] for r in ph[lv] if r[k] is not None] for k, _ in X1_PHASES}
                                for lv in levels}, n={lv: len(ph[lv]) for lv in levels})
    ax.set_title(f"Serving cold start, batch 1: phases of the cold request by level ({n_label})\n"
                 "box = interquartile range, line = median, whiskers = min – max; "
                 "n under a box: fewer values drawn (phase unresolved, or ≤ 0 s on the log axis)", fontsize=10.5)
    savefig(fig, "24_x1_b1_cold_phases_box.png")

    l1c, l2c = np.median(g[("L1", "cold")]), np.median(g[("L2", "cold")])
    pm = np.median(pull) * 1000
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    labels = ["L1 cold (measured)", "L2 cold + pull_s", "L2 cold (measured)"]
    ax.barh(labels[2], l2c, color=COL["L2"])
    ax.barh(labels[1], l2c, color=COL["L2"])
    ax.barh(labels[1], pm, left=l2c, color="#E69F00", label="image pull (median pull_s)")
    ax.barh(labels[0], l1c, color=COL["L1"])
    for y, v in zip(labels, [l1c, l2c + pm, l2c]):
        ax.annotate(f"{v:.0f} ms", (v + 50, y), va="center", fontsize=9)
    ax.set_xlim(0, max(l1c, l2c + pm) * 1.16)
    ax.set_xlabel("median latency [ms]")
    ax.set_title(f"Serving, batch 1: the L1 – L2 gap against the measured image pull (medians, {n_label})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8.5)
    ax.grid(axis="y", visible=False)
    savefig(fig, "06_x1_b1_pull_explains_gap.png")
    return md, md_ph, md_pull


# ----------------------------------------------------------------------------------------------- training x2
X2_PHASES = [("send_to_process_s", "send → process start"), ("imports_s", "imports"),
             ("to_load_data_s", "process → load-data start"), ("load_data_s", "load data"),
             ("to_train_s", "load data → train start"), ("send_to_train_s", "send → train start (total)"),
             ("pull_s", "image pull (pull_s)")]


X2_DECOMP = [("message_to_pod", "message → pod created (KEDA)"), ("schedule", "schedule"),
             ("image_pull", "image pull"), ("container_create", "container create"),
             ("imports", "runtime start + imports"), ("to_load_data", "imports → load-data start"),
             ("load_data", "load data")]


def section_x2():
    """Training cold start, levels L2 / L1 interleaved per repetition. Phase tables from the trainer's telemetry
    (x2.csv), the per-rep decomposition from phases.csv (pod events + telemetry)."""
    levels = ["L1", "L2"]
    data = {lv: [r for r in read(RUN_X2 / "x2.csv") if r["level"] == lv] for lv in levels}
    md = {}
    for lv, rows in data.items():
        sel = []
        for key, label in X2_PHASES:
            v = [float(r[key]) for r in rows if r.get(key, "") != ""]
            if v:
                sel.append((label, v))
        md[lv] = table(sel, "s", 2, f"t5_x2_{lv.lower()}_phases", "Phase")

    ph = {lv: sorted((r for r in read(RUN_X2 / "phases.csv") if r["level"] == lv), key=lambda r: int(r["rep"]))
          for lv in levels}
    val = lambda lv, k: [float(r[k] or 0) for r in ph[lv]]  # noqa: E731
    md_dec = {lv: table([(n, val(lv, k)) for k, n in X2_DECOMP] + [("total message → train start", val(lv, "total_s"))],
                        "s", 2, f"t6_x2_{lv.lower()}_decomposition", "Phase") for lv in levels}
    cols = ["#999999", "#444444", "#E69F00", "#F0E442", COL["L1"], "#56B4E9", COL["L2"]]

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    tot = stacked_bars(ax, levels, [(n, [np.mean(val(lv, k)) for lv in levels]) for k, n in X2_DECOMP], cols)
    for y, t in zip(levels, tot):
        ax.annotate(f"mean {t:.2f} s", (t + 0.15, y), va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(tot) * 1.14)
    ax.set_xlabel("seconds from the retrain message to train start (mean per phase)")
    ax.set_title("Training cold start: mean phase breakdown by level (x2)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=8)
    ax.grid(axis="y", visible=False)
    savefig(fig, "07_x2_phase_breakdown.png")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    phase_boxes(ax, X2_DECOMP, {lv: {k: val(lv, k) for k, _ in X2_DECOMP} for lv in levels})
    ax.set_title("Training cold start: phases from the retrain message to train start by level (x2)\n"
                 "box = interquartile range, line = median, whiskers = min – max", fontsize=10.5)
    savefig(fig, "25_x2_phases_box.png")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    box(ax, [(lv, [float(r["send_to_train_s"]) for r in data[lv]], COL[lv]) for lv in levels], log=False,
        ylabel="send → train start [s]", dec=2)
    ax.set_ylim(0, None)
    ax.set_title("Training cold start: send → train start by level (x2)\n"
                 "box = interquartile range, line = median, whiskers = min – max", fontsize=10.5)
    savefig(fig, "08_x2_send_to_train_box.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharex=True, sharey=True)
    for ax, lv in zip(axes, levels):
        stacked_bars(ax, [f"rep {r['rep']}" for r in ph[lv]], [(n, val(lv, k)) for k, n in X2_DECOMP], cols)
        ax.set_xlabel("seconds from message sent")
        ax.set_title(f"{lv}: {'image evicted' if lv == 'L1' else 'image cached'}")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Training cold start: per-rep decomposition, message → train start (x2)", fontsize=11,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    savefig(fig, "09_x2_per_rep.png")
    return md, md_dec


# ----------------------------------------------------------------------------------------------- E5-E8 (x4-x7)
def plain_table(header, rows, path_stem, align=None):
    """Free-form table (not the stats layout) -> tables/<stem>.csv + .md. align: one of 'l'/'r' per column."""
    with open(TAB / f"{path_stem}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    align = align or ["l"] + ["r"] * (len(header) - 1)
    md = "| " + " | ".join(header) + " |\n|" + "|".join("---:" if a == "r" else "---" for a in align) + "|\n"
    md += "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)
    (TAB / f"{path_stem}.md").write_text(md)
    return md


def copy_figure(src, name):
    """x5_scaling.png is rendered by experiments/x5_analysis.py and copied; the other E5-E8 figures are redrawn here."""
    shutil.copyfile(src, FIG / name)


SEED_COL = {0: "#0072B2", 1: "#D55E00", 2: "#009E73"}
DRIFT_BAND = {"clean": ("clean", "#FFFFFF"), "haze": ("haze rising", "#F3E9C6"), "season": ("season + haze", "#F6D5C3")}
TAU, DELTA = 0.85, 0.05  # monitor thresholds (manifests/eurosat/06-monitor.yaml)


def x4_axis(ax, blocks, drift, acc, events, color, label):
    """Champion live accuracy per block on drift-phase bands; events: {block: set of 'T' / 'P' / 'R'}."""
    x = np.arange(len(blocks))
    start = 0
    for i in range(1, len(blocks) + 1):  # one band per run of blocks with the same drift kind
        if i == len(blocks) or drift[blocks[i]]["kind"] != drift[blocks[start]]["kind"]:
            name, shade = DRIFT_BAND[drift[blocks[start]]["kind"]]
            ax.axvspan(start - 0.5, i - 0.5, color=shade, lw=0, zorder=0)
            ax.text((start + i - 1) / 2, 1.035, name, ha="center", va="bottom", fontsize=8.5, color="#555555")
            start = i
    y = np.array([acc[b] for b in blocks])
    ax.axhline(TAU, color="#888888", lw=0.9, ls=":")
    ax.text(len(blocks) - 0.35, TAU, f"τ = {TAU}", fontsize=8, va="center", color="#555555",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.plot(x, y, "-o", color=color, lw=1.8, ms=4.5, label=label, zorder=3)
    for mark, marker, name, dy in (("T", "v", "retrain requested", 1), ("P", "^", "candidate promoted", 1),
                                   ("R", "X", "candidate rolled back", 1)):
        sel = [i for i, b in enumerate(blocks) if mark in events.get(b, ())]
        if sel:
            ax.scatter(x[sel], y[sel], marker=marker, s=95, facecolor="#D62728" if mark == "T" else "white",
                       edgecolor="#D62728" if mark == "T" else INK, lw=1.3, zorder=4 if mark == "T" else 5,
                       label=name)
    ax.set_xlim(-0.5, len(blocks) + 0.9)
    ax.set_ylim(0.2, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels([b[-2:] for b in blocks], fontsize=9)
    ax.set_ylabel("live accuracy")
    ax.grid(axis="x", visible=False)


def x4_figures(acc, drift, events):
    blocks = sorted(acc[next(iter(acc))])
    for seed in acc:
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        x4_axis(ax, blocks, drift, acc[seed], events[seed], SEED_COL[seed], "champion live accuracy")
        ax.set_xlabel("data block")
        ax.set_title(f"CT/CD loop under drift (E5), trainer seed {seed}: champion live accuracy per block", pad=18)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.5)
        savefig(fig, f"1{seed}_x4_seed{seed}_live_accuracy.png")
    fig, axes = plt.subplots(len(acc), 1, figsize=(9.5, 2.75 * len(acc)), sharex=True)
    for ax, seed in zip(axes, acc):
        x4_axis(ax, blocks, drift, acc[seed], events[seed], SEED_COL[seed], "champion live accuracy")
        ax.text(0.012, 0.08, f"seed {seed}", transform=ax.transAxes, fontsize=10, fontweight="bold",
                color=SEED_COL[seed])
    axes[-1].set_xlabel("data block")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:], labels[1:], loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("CT/CD loop under drift (E5): champion live accuracy per block, three trainer seeds",
                 fontsize=11, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0.035, 1, 0.985))
    savefig(fig, "16_x4_all_seeds_live_accuracy.png")


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def section_x4():
    """E5: CT/CD loop with drift, three trainer seeds."""
    per_seed, acc, events = [], {}, {}
    for seed, run in RUN_X4.items():
        meta = json.loads((run / "run.json").read_text())
        dec = jsonl(run / "decisions.jsonl")
        blocks = read(run / "blocks.csv")
        req = read(run / "requests.csv")
        tel = jsonl(run / "telemetry.jsonl")
        acc[seed] = {d["block"]: d["champion"]["accuracy"] for d in dec if d.get("champion")}
        drift = {d["block"]: d["drift"] for d in dec}
        events[seed] = defaultdict(set)
        for d in dec:
            if d.get("retrain") and d["retrain"] != "bootstrap":
                events[seed][d["block"]].add("T")
            if d.get("decision") and d["decision"].get("promoted") is not None:
                events[seed][d["block"]].add("P" if d["decision"]["promoted"] else "R")
        triggers = [d["block"][-2:] for d in dec if d.get("retrain") and d["retrain"] != "bootstrap"]
        promos = [d for d in dec if d.get("decision") and d["decision"].get("promoted")]
        jobs = [float(b["t_job_end"]) - float(b["t_job_start"]) for b in blocks if b["t_job_start"]]
        # threads telemetry: one line per thread change; a Job reached CPU_MAX if any line says new == 4
        reached = defaultdict(int)
        for t in tel:
            if t["telemetry"] == "threads":
                reached[(t["pod"], t["block"])] = max(reached[(t["pod"], t["block"])], t["new"])
        worst = min(acc[seed], key=acc[seed].get)
        per_seed.append([
            f"seed {seed}", f"{acc[seed]['block_01']:.3f}", ", ".join(triggers),
            ", ".join(p["block"][-2:] for p in promos),
            "; ".join(f"{p['decision']['candidate_acc']:.2f} / {p['decision']['champion_acc']:.2f}" for p in promos),
            f"{acc[seed][worst]:.2f} (block {worst[-2:]})",
            f"{min(jobs):.0f} – {max(jobs):.0f}",
            f"{sum(v == 4 for v in reached.values())} / {len(reached)}",
            f"{sum(r['status'] == '200' for r in req)} / {len(req)}",
            f"{(meta['t_end'] - meta['t_start']) / 60:.1f}",
            str(sum(1 for b in blocks if b["warning"])),
        ])
    md = plain_table(["Seed", "Baseline acc (block 01)", "Retrain triggered at", "Promoted at",
                      "Candidate / champion acc at promotion", "Min champion acc", "Retrain Job [s]",
                      "Jobs reaching 4 cores", "Requests 200 / total", "Run [min]", "Clock warnings"],
                     per_seed, "t7_x4_seeds", ["l"] + ["r"] * 10)
    seeds = list(RUN_X4)
    rows = []
    for b in sorted(acc[seeds[0]]):
        dr = drift[b]
        kind = f"{dr['kind']} t={dr['t']}" if dr["kind"] != "season" else f"season t={dr['t']} on haze t={dr['base']['t']}"
        rows.append([b[-2:], kind] + [f"{acc[s][b]:.3f}" for s in seeds])
    md_blocks = plain_table(["Block", "Drift"] + [f"seed {s}" for s in seeds], rows, "t7_x4_block_accuracy",
                            ["l", "l"] + ["r"] * len(seeds))
    x4_figures(acc, drift, events)
    return md, md_blocks


def section_x5():
    """E6: CPU scaling curve of the trainer."""
    summ = read(RUN_X5 / "x5_summary.csv")
    fit = json.loads((RUN_X5 / "x5_fit.json").read_text())
    rows = [[r["cores"], r["reps"], f"{float(r['ips_median']):.2f}", f"{float(r['ips_min']):.2f} – {float(r['ips_max']):.2f}",
             f"{float(r['cv']) * 100:.1f} %", f"{float(r['speedup']):.2f}", f"{float(r['efficiency']):.2f}",
             f"+{float(r['marginal_gain_per_core']) * 100:.1f} %" if r["marginal_gain_per_core"] else "–"]
            for r in summ]
    md = plain_table(["Cores", "n", "img/s median", "img/s range", "CV", "Speed-up", "Efficiency",
                      "Gain per added core (to next point)"], rows, "t8_x5_scaling")
    f = fit["serial_fraction"]
    amdahl = lambda n: 1 / (f + (1 - f) / n)  # noqa: E731
    rows = [[f"{a} → {a + 1}", f"+{(amdahl(a + 1) / amdahl(a) - 1) * 100:.1f} %"] for a in range(3, 8)]
    md_fit = plain_table(["Step", "Gain predicted by the Amdahl fit"], rows, "t8_x5_amdahl_gain")
    copy_figure(RUN_X5 / "x5_scaling.png", "13_x5_scaling.png")
    return md, md_fit, fit


def section_x7():
    """E8: controller vs static sizing, S2 / Smax / C1 / C2 x 5 reps."""
    from scipy.stats import mannwhitneyu
    data = read(RUN_X7 / "x7.csv")
    by = defaultdict(list)
    for r in data:
        by[r["condition"]].append(r)
    col = lambda c, k: np.array([float(r[k]) for r in by[c]])  # noqa: E731
    rows = []
    for c, rs in by.items():
        j, res, used = col(c, "job_s"), col(c, "reserved_core_s"), col(c, "used_core_s")
        # median time of the k-th step over the reps that made it ("3s:2 153s:3 294s:4")
        steps = defaultdict(list)
        for r in rs:
            for k, part in enumerate(r["cpu_timeline"].split()):
                t, cores = part.split("s:")
                steps[(k, cores)].append(float(t))
        tl = " → ".join(f"{cores}" + (f" @{np.median(ts):.0f} s" if k else "") +
                        (f" ({len(ts)}/{len(rs)})" if len(ts) < len(rs) else "")
                        for (k, cores), ts in sorted(steps.items()))
        rows.append([c, rs[0]["start_cores"], "on" if rs[0]["controller"] == "1" else "off",
                     f"{np.median(j):.0f} ({j.min():.0f} – {j.max():.0f})",
                     f"{np.median(res):.0f} ({res.min():.0f} – {res.max():.0f})",
                     f"{np.median(used / res):.2f}", f"{sum(r['job_ok'] == '1' for r in rs)} / {len(rs)}", tl])
    md = plain_table(["Condition", "Start cores", "Controller", "Job time [s]", "Reserved core·s",
                      "Used / reserved", "Jobs OK", "Core timeline (median step time)"], rows, "t10_x7_conditions",
                     ["l", "r", "l", "r", "r", "r", "r", "l"])
    tests = []
    for a, b in [("Smax", "S2"), ("C2", "S2"), ("C2", "Smax"), ("C1", "S2"), ("C1", "C2")]:
        cells = [f"{a} vs {b}"]
        for k in ("job_s", "reserved_core_s"):
            cells += [f"{np.median(col(a, k)) / np.median(col(b, k)):.3f}", f"{mannwhitneyu(col(a, k), col(b, k)).pvalue:.3f}"]
        tests.append(cells)
    md_tests = plain_table(["Comparison", "Job time ratio", "p", "Core·s ratio", "p"], tests, "t10_x7_tests")
    # Static n cores estimated from S2: train phase scaled by the x5 throughput ratio, fixed overheads kept.
    ips = {int(r["cores"]): float(r["ips_median"]) for r in read(RUN_X5 / "x5_summary.csv")}
    tp2 = np.median(col("S2", "train_phase_s"))
    job_over = np.median(col("S2", "job_s") - col("S2", "train_phase_s"))
    res_over = np.median(col("S2", "train_s") - col("S2", "train_phase_s"))
    est = []
    for n in (3, 4):
        tp = tp2 * ips[2] / ips[n]
        est.append([f"S{n} (estimated)", f"{tp + job_over:.0f}", f"{n * (tp + res_over):.0f}"])
    est.append(["Smax = S4 (measured)", f"{np.median(col('Smax', 'job_s')):.0f}", f"{np.median(col('Smax', 'reserved_core_s')):.0f}"])
    est.append(["C2 (measured)", f"{np.median(col('C2', 'job_s')):.0f}", f"{np.median(col('C2', 'reserved_core_s')):.0f}"])
    md_est = plain_table(["Configuration", "Job time [s]", "Reserved core·s"], est, "t10_x7_static_estimate")
    # Resize chain (experiments/x7/resize_chain.py): one row per controller resize, all controller Jobs.
    chain = read(RUN_X7 / "resize_chain.csv")
    keys = [("starved_to_alert_s", "Training start or previous patch → alert [s]", 0),
            ("alert_to_decision_s", "Alert → patch [s]", 2), ("patch_to_completed_s", "Patch → resize completed [s]", 2),
            ("patch_to_threads_s", "Patch → trainer raises its threads [s]", 1),
            ("patch_to_ips_up_s", "Patch → img/s up (upper bound) [s]", 1),
            ("alert_to_ips_up_s", "Alert → img/s up (upper bound) [s]", 1)]

    def cell(rows, key, dec):
        v = [float(r[key]) for r in rows if r[key] != ""]
        return f"{np.median(v):.{dec}f} ({min(v):.{dec}f} – {max(v):.{dec}f})"

    steps = sorted({(r["cpu_from"], r["cpu_to"]) for r in chain})
    body = [[f"{a} → {b} cores", len(sel)] + [cell(sel, k, d) for k, _, d in keys]
            for a, b in steps for sel in [[r for r in chain if (r["cpu_from"], r["cpu_to"]) == (a, b)]]]
    body.append(["all resizes", len(chain)] + [cell(chain, k, d) for k, _, d in keys])
    md_chain = plain_table(["Step", "n"] + [name for _, name, _ in keys], body, "t10_x7_resize_chain")
    copy_figure(RUN_X7 / "resize_chain_C1.png", "22_x7_resize_chain_C1.png")
    copy_figure(RUN_X7 / "resize_chain_C2.png", "23_x7_resize_chain_C2.png")
    return md, md_tests, md_est, md_chain


# ------------------------------------------------------------------------- E3: inference scaling with traffic
MAX_REPLICAS, UTILISATION, HOLD_S = 3, 0.7, 240  # maxReplicas, Knative target utilisation, x3b --hold-s default


def loadgen_module():
    """Cold flags use the same rule as the experiment code (experiments/lib/loadgen.py), not a copy of it."""
    sys.path.insert(0, str(HERE.parent / "experiments/lib"))
    import loadgen
    return loadgen


def predictor_pods(run):
    """(podevents rows of the predictor, {pod: {event: first time}}) for pods whose creation was observed."""
    rows = [dict(r, pod=r["pod"].strip()) for r in read(run / "podevents.csv") if r["namespace"] == "models"]
    pods = defaultdict(dict)
    for r in rows:
        if r["pod"]:
            pods[r["pod"]].setdefault(r["event"], float(r["t"]))
    return rows, {p: e for p, e in pods.items() if "created" in e}


def overlap(intervals, a, b):
    """Total time the intervals spend inside [a, b] (pod-seconds)."""
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in intervals)


def section_x3b(service_s=None):
    """E3b: staircase of rates 0 -> saturation -> 0, three runs. Unless given, the service time S is the
    median latency of this run's warm requests at the levels of at most 0.1 req/s (no queueing there)."""
    lg = loadgen_module()
    rows, pods = predictor_pods(RUN_X3B)
    ready = lg.ready_intervals(rows)
    exist = [(e["created"], e.get("deleted", np.inf)) for e in pods.values()]
    samples = read(RUN_X3B / "samples.csv")
    for r, c in zip(samples, lg.cold_flags([float(r["t_send"]) for r in samples], ready)):
        r["cold"] = c
    if service_s is None:
        service_s = st.median(float(r["latency_ms"]) for r in samples
                              if not r["cold"] and float(r["rate_rps"]) <= 0.1) / 1000
    runs = sorted({int(r["run"]) for r in samples})
    segs = defaultdict(list)
    for r in samples:
        segs[(int(r["run"]), int(r["segment"]))].append(r)
    # Segments run back to back, HOLD_S each: the run start is the earliest (first send - HOLD_S * segment).
    start = {run: min(min(float(r["t_sched"]) for r in v) - HOLD_S * s for (rn, s), v in segs.items() if rn == run)
             for run in runs}
    count = lambda ivs, t: sum(a <= t < b for a, b in ivs)  # noqa: E731
    level, per_run = defaultdict(list), []
    for (run, s), v in sorted(segs.items()):
        a = start[run] + HOLD_S * s
        b = a + HOLD_S
        lat = [float(r["latency_ms"]) for r in v]
        grid = np.arange(a, b, 0.5)
        n_ready = np.array([count(ready, t) for t in grid])
        level[(v[0]["direction"], float(v[0]["rate_rps"]))].append(dict(
            n=len(v), lat=lat, cold=sum(r["cold"] for r in v), ready=n_ready,
            ready_s=overlap(ready, a, b), exist_s=overlap(exist, a, b),
            starts=sum(a <= c < b for c, _ in exist), fail=sum(r["status"] != "200" for r in v)))
    rates = sorted({k[1] for k in level})
    order = [("up", r) for r in rates] + [("down", r) for r in rates[-2::-1]]
    body, fig_rows = [], []
    for key in order:
        d, rate = level[key], key[1]
        n, lat = sum(x["n"] for x in d), np.concatenate([x["lat"] for x in d])
        n_ready = np.concatenate([x["ready"] for x in d])
        t = HOLD_S * len(d)
        expect = min(MAX_REPLICAS, int(np.ceil(rate * service_s / UTILISATION)))
        ready_mean, exist_mean = sum(x["ready_s"] for x in d) / t, sum(x["exist_s"] for x in d) / t
        body.append([key[0], f"{rate:.3g}", n, f"{n / t:.3f}", sum(x["fail"] for x in d), f"{np.median(lat):.0f}",
                     f"{np.percentile(lat, 95):.0f}", f"{sum(x['cold'] for x in d) / n * 100:.0f} %",
                     f"{ready_mean:.2f}", f"{(n_ready == 0).mean() * 100:.0f} %", int(n_ready.max()), expect,
                     f"{exist_mean:.2f}", f"{sum(x['starts'] for x in d) / (t / 60):.1f}",
                     f"{sum(x['exist_s'] for x in d) / n:.1f}",
                     f"{t / n:.1f}" if rate * service_s <= 1 else "– (above one pod's capacity)"])
        fig_rows.append(dict(direction=key[0], rate=rate, ready=ready_mean, exist=exist_mean, expect=expect,
                             per_run=[x["ready_s"] / HOLD_S for x in d], exist_req=sum(x["exist_s"] for x in d) / n,
                             ready_req=sum(x["ready_s"] for x in d) / n, p50=np.median(lat),
                             p95=np.percentile(lat, 95)))
    md = plain_table(["Direction", "Offered rate [req/s]", "Requests (3 runs)", "Achieved rate [req/s]", "Non-200",
                      "Latency p50 [ms]", "Latency p95 [ms]", "Requests with no Ready pod", "Ready pods, time mean",
                      "Time with 0 Ready pods", "Ready pods, max", "Pods expected ⌈λS / 0.7⌉, capped at 3",
                      "Existing pods, time mean", "Pod starts per minute", "Existing pod·s per request",
                      "Standing pod (minReplicas 1): pod·s per request"], body, "t12_x3b_levels",
                     align=["l"] + ["r"] * 15)
    top = max(rates)
    for run in runs:
        v = [r for r in samples if int(r["run"]) == run]
        t_first, t_last = min(float(r["t_send"]) for r in v), max(float(r["t_recv"]) for r in v)
        mine = [e for e in pods.values() if t_first - 1 <= e["created"] <= t_last + 1]
        full = next((t - t_first for t in np.arange(t_first, t_last, 0.5) if count(ready, t) >= MAX_REPLICAS), None)
        lat_top = [float(r["latency_ms"]) for r in segs[(run, rates.index(top))]]
        half = len(lat_top) // 2
        per_run.append([run, len(v), sum(r["status"] != "200" for r in v), len(mine),
                        max(count(ready, t) for t in np.arange(t_first, t_last, 0.5)),
                        f"{min(a for a, _ in ready if a >= t_first - 1) - t_first:.1f}",
                        "–" if full is None else f"{full:.0f}",
                        f"{np.median(lat_top[:half]):.0f} / {np.median(lat_top[half:]):.0f}",
                        f"{max(min(e[x] for x in ('terminating', 'not_ready') if x in e) for e in mine if 'ready' in e) - t_last:.0f}",
                        f"{max(e['deleted'] for e in mine) - t_last:.0f}"])
    md_runs = plain_table(["Run", "Requests", "Non-200", "Pods created", "Ready pods, max",
                           "First request → first pod Ready [s]", "First request → 3 pods Ready for the first time [s]",
                           f"p50 at {top:g} req/s, first / second half of the level [ms]",
                           "Last response → last pod terminating [s]", "Last response → zero pods [s]"],
                          per_run, "t12_x3b_runs")

    # Figure 18: one run over time
    run = runs[0]
    v = sorted((r for r in samples if int(r["run"]) == run), key=lambda r: float(r["t_send"]))
    t0 = start[run]
    end = max(float(r["t_recv"]) for r in v) + 60
    grid = np.arange(t0, end, 1.0)
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.5, 1.5]))
    steps = [(float(segs[(run, s)][0]["rate_rps"])) for s in range(len(order))]
    axes[0].step([HOLD_S * i for i in range(len(steps) + 1)], steps + [0], where="post", color=INK, lw=1.6)
    for i, r in enumerate(steps):
        axes[0].text(HOLD_S * (i + 0.5), r + 0.18, f"{r:.3g}", ha="center", fontsize=8.5)
    axes[0].set_ylabel("offered rate\n[req/s]")
    axes[0].set_ylim(0, 3.7)
    axes[1].fill_between(grid - t0, [count(exist, t) for t in grid], step="post", color="#C9D6E3", lw=0,
                         label="existing pods (starting, Ready or terminating)")
    axes[1].step(grid - t0, [count(ready, t) for t in grid], where="post", color=COL["L2"], lw=1.1,
                 label="Ready pods")
    axes[1].axhline(MAX_REPLICAS, color="#888888", lw=0.9, ls=":")
    axes[1].text(end - t0, MAX_REPLICAS + 0.15, "maxReplicas = 3", ha="right", fontsize=8.5, color="#555555")
    axes[1].set_ylabel("predictor pods")
    axes[1].legend(loc="upper left", fontsize=8.5, ncol=2)
    width = 30
    edges = np.arange(0, end - t0, width)
    sends, lat = np.array([float(r["t_send"]) - t0 for r in v]), np.array([float(r["latency_ms"]) / 1000 for r in v])
    mids, p50, p95 = [], [], []
    for a in edges:
        sel = lat[(sends >= a) & (sends < a + width)]
        if len(sel):
            mids.append(a + width / 2), p50.append(np.median(sel)), p95.append(np.percentile(sel, 95))
    axes[2].scatter(sends, lat, s=3, color="#BBBBBB", lw=0, label="single requests", zorder=2)
    axes[2].plot(mids, p95, "-", color=COL["L1"], lw=1.6, label="p95 per 30 s", zorder=3)
    axes[2].plot(mids, p50, "-", color=COL["L2"], lw=1.6, label="p50 per 30 s", zorder=3)
    axes[2].set_yscale("log")
    axes[2].set_yticks([1, 2, 5, 10])
    axes[2].set_yticklabels(["1", "2", "5", "10"])
    axes[2].minorticks_off()
    axes[2].set_ylabel("latency [s], log scale")
    axes[2].set_xlabel(f"seconds from the start of run {run}")
    axes[2].legend(loc="upper left", fontsize=8.5, ncol=3)
    for ax in axes:
        for i in range(1, len(steps) + 1):
            ax.axvline(HOLD_S * i, color=GRID, lw=0.8, zorder=1)
        ax.grid(axis="x", visible=False)
    axes[0].set_title(f"Rate staircase (E3b), run {run}: offered rate, predictor pods and latency")
    fig.tight_layout()
    savefig(fig, "18_x3b_timeline.png")

    # Figure 19: pods vs rate, and what scale-to-zero reserves per request
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.6))
    xs = np.logspace(np.log10(0.012), np.log10(3.6), 400)
    a1.step(xs, [min(MAX_REPLICAS, np.ceil(x * service_s / UTILISATION)) for x in xs], where="post", color="#666666",
            ls="--", lw=1.5, label="expected while active: min(3, ⌈λS / 0.7⌉)")
    for direction, marker, color in (("up", "^", COL["L2"]), ("down", "v", COL["L1"])):
        pts = [p for p in fig_rows if p["direction"] == direction]
        a1.plot([p["rate"] for p in pts], [p["ready"] for p in pts], marker=marker, color=color, lw=1.2, ms=7,
                label=f"Ready pods, time mean, rate going {direction}")
        a1.plot([p["rate"] for p in pts], [p["exist"] for p in pts], marker=marker, color=color, lw=1.0, ms=6,
                ls=":", mfc="white", label=f"existing pods, time mean, rate going {direction}")
    a1.set_xscale("log")
    a1.set_xlabel("offered rate λ [req/s]")
    a1.set_ylabel("predictor pods")
    a1.set_title("Pods against traffic (E3b)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8)
    one = xs[xs * service_s <= 1]  # one pod serves at most 1/S req/s
    a2.plot(one, 1 / one, "-", color=COL["L3"], lw=1.8,
            label="one standing pod (minReplicas 1): 1/λ, up to its capacity")
    up = sorted((p for p in fig_rows), key=lambda p: p["rate"])
    for key, style, name in (("exist_req", "o", "scale to zero, existing pods (E3b)"),
                             ("ready_req", "D", "scale to zero, Ready pods only (E3b)")):
        a2.scatter([p["rate"] for p in up], [p[key] for p in up], marker=style, s=42,
                   facecolor=COL["L2"] if key == "exist_req" else "white", edgecolor=COL["L2"], lw=1.3, zorder=3,
                   label=name)
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlabel("request rate λ [req/s]")
    a2.set_ylabel("pod·seconds per request")
    a2.set_title("What each request reserves")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8)
    fig.tight_layout()
    savefig(fig, "19_x3b_pods_and_cost.png")
    copy_figure(RUN_X3B / "quickcheck.png", "21_x3b_quickcheck.png")
    return md, md_runs, service_s


def build_document():
    """results_analysis.template.md + tables/*.md -> results_analysis.md ({table_stem} placeholders)."""
    import re
    doc = (HERE / "results_analysis.template.md").read_text()
    for p in TAB.glob("*.md"):
        doc = doc.replace("{" + p.stem + "}", p.read_text().strip())
    left = re.findall(r"\{t\d+_[a-z0-9_]+\}", doc)
    assert not left, f"unfilled table placeholders: {left}"
    (HERE / "results_analysis.md").write_text(doc)


if __name__ == "__main__":
    section_x1()
    section_x2()
    section_x4()
    section_x5()
    section_x7()
    section_x3b()
    build_document()
    print("figures:", *sorted(p.name for p in FIG.glob("*.png")), sep="\n  ")
    print("tables:", *sorted(p.name for p in TAB.glob("*.md")), sep="\n  ")
