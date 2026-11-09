#!/usr/bin/env python3
"""Regenerates every figure and table in Results_analysis/ from the raw run directories.

usage: .venv/bin/python Results_analysis/make_analysis.py [RESULTS_DIR]

RESULTS_DIR defaults to the main checkout's experiments/results (the runs are not committed, so they are not
present in a worktree). Outputs: figures/*.png, tables/*.csv, tables/*.md (consumed by results_analysis.md).
"""
import csv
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
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/mateusz/Enigneering_thesis/experiments/results")

RUN_B1 = RESULTS / "x1-L2-L3-b1-20261109-001009"
RUN_B16 = RESULTS / "x1-L2-L1-L3-b16-20261108-232520"
RUN_X2 = {"L1": RESULTS / "x2-L1-20261109-003357", "L2": RESULTS / "x2-L2-20261109-002228",
          "WARMPOD": RESULTS / "x2-WARMPOD-20261109-003119"}

# Okabe-Ito (colour-blind safe); one colour per level, used everywhere
COL = {"L1": "#D55E00", "L2": "#0072B2", "L3": "#009E73", "WARMPOD": "#CC79A7"}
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
    """rows: [(label, values)] -> writes tables/<stem>.csv and .md, returns the markdown."""
    f = lambda x: f"{x:.{dec}f}"  # noqa: E731
    header = [first_col, "n", f"median [{unit}]", f"mean ± sd [{unit}]", f"p95 [{unit}]", f"range [{unit}]"]
    body, raw = [], []
    for label, v in rows:
        s = stats(v)
        body.append([label, str(s["n"]), f(s["median"]), f"{f(s['mean'])} ± {f(s['sd'])}", f(s["p95"]),
                     f"{f(s['min'])} – {f(s['max'])}"])
        raw.append([label, s["n"], s["median"], s["mean"], s["sd"], s["p95"], s["min"], s["max"]])
    with open(TAB / f"{path_stem}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([first_col, "n", f"median_{unit}", f"mean_{unit}", f"sd_{unit}", f"p95_{unit}", f"min_{unit}",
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
    ax.legend(loc="center right", fontsize=8.5)


def strip(ax, series, log=True, ylabel="latency [ms]", dec=0):
    """series: [(label, values, colour)] -> box (IQR) + jittered points + median label."""
    rng = np.random.default_rng(0)
    for i, (label, v, color) in enumerate(series):
        v = np.asarray(v, float)
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor=color, lw=1.4), whiskerprops=dict(color=color),
                   capprops=dict(color=color), medianprops=dict(color=color, lw=2.4))
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=14, color=color, alpha=0.55, lw=0, zorder=3)
        ax.annotate(f"{np.median(v):.{dec}f}", (i + 0.3, np.median(v)), fontsize=8.5, va="center", color=color)
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([s[0] for s in series], fontsize=9)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="x", visible=False)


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


def x1_pod_phases(run):
    """Per-cold-request pod timeline from podevents: [(rep, {phase: seconds})]; flags mismatched pod matches."""
    ev = defaultdict(dict)
    for e in read(run / "podevents.csv"):
        ev[e["pod"]].setdefault(e["event"], float(e["t"]))
    out = []
    for s in (r for r in read(run / "samples.csv") if r["kind"] == "cold"):
        ts, te = float(s["t_send"]), float(s["t_recv"])
        cand = [(d["created"], p) for p, d in ev.items() if "created" in d and ts - 0.5 <= d["created"] <= te]
        if not cand:
            continue
        d = ev[min(cand)[1]]
        if d["ready"] > te + 0.2:  # matched a different (autoscaler-overshoot) pod: unreliable
            out.append((int(s["rep"]), None))
            continue
        out.append((int(s["rep"]), {
            "request → pod created": d["created"] - ts,
            "created → scheduled": d["scheduled"] - d["created"],
            "scheduled → storage-initializer done": d["init_end"] - d["scheduled"],
            "init done → container started": d["container_start"] - d["init_end"],
            "container started → ready": d["ready"] - d["container_start"],
            "ready → response": te - d["ready"]}))
    return out


def section_x1_b1():
    order = [("L2", "cold"), ("L2", "warm"), ("L3", "l3_first"), ("L3", "warm")]
    g = x1_groups(RUN_B1, order)
    md = table([(LABEL[k], g[k]) for k in order], "ms", 1, "t1_x1_b1_latency")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ecdf(ax, [(LABEL[("L2", "cold")], g[("L2", "cold")], COL["L2"], "-"),
              (LABEL[("L2", "warm")], g[("L2", "warm")], COL["L2"], "--"),
              (LABEL[("L3", "l3_first")], g[("L3", "l3_first")], COL["L3"], "-"),
              (LABEL[("L3", "warm")], g[("L3", "warm")], COL["L3"], "--")])
    ax.set_title("Serving cold start, batch 1: latency ECDF (x1-L2-L3-b1)")
    savefig(fig, "01_x1_b1_latency_ecdf.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    strip(ax, [(LABEL[k], g[k], COL[k[0]]) for k in order])
    ax.set_title("Serving cold start, batch 1: latency per request (log scale)")
    savefig(fig, "02_x1_b1_latency_strip.png")

    ph = [(rep, p) for rep, p in x1_pod_phases(RUN_B1) if p]
    names = list(ph[0][1].keys())
    md2 = table([(n, [p[n] for _, p in ph]) for n in names], "s", 2, "t2_x1_b1_cold_phases", "Phase")
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    reps = [f"rep {r}" for r, _ in ph]
    cols = ["#999999", "#E69F00", COL["L2"], "#56B4E9", "#F0E442", "#CCCCCC"]
    stacked_bars(ax, reps, [(n, [p[n] for _, p in ph]) for n in names], cols)
    ax.invert_yaxis()
    ax.set_xlabel("seconds from request sent")
    ax.set_title("Serving cold start, batch 1: pod timeline per cold request (L2)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
    ax.grid(axis="y", visible=False)
    savefig(fig, "03_x1_b1_cold_phases.png")
    return md, md2, [r for r, p in x1_pod_phases(RUN_B1) if p is None]


def section_x1_b16():
    order = [("L2", "cold"), ("L1", "cold"), ("L3", "l3_first"), ("L2", "warm"), ("L1", "warm"), ("L3", "warm")]
    g = x1_groups(RUN_B16, order)
    pull = [float(r["pull_s"]) for r in read(RUN_B16 / "samples.csv") if r["level"] == "L1" and r["kind"] == "cold"]
    md = table([(LABEL[k], g[k]) for k in order], "ms", 1, "t3_x1_b16_latency")
    md_pull = table([("L1 image pull (pull_s)", pull)], "s", 3, "t4_x1_b16_pull", "Quantity")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ecdf(ax, [(LABEL[("L1", "cold")], g[("L1", "cold")], COL["L1"], "-"),
              (LABEL[("L2", "cold")], g[("L2", "cold")], COL["L2"], "-"),
              (LABEL[("L3", "l3_first")], g[("L3", "l3_first")], COL["L3"], "-"),
              ("warm (L1/L2/L3 pooled)", g[("L1", "warm")] + g[("L2", "warm")] + g[("L3", "warm")], "#666666", "--")])
    ax.set_title("Serving cold start, batch 16: latency ECDF (x1-L2-L1-L3-b16)")
    savefig(fig, "04_x1_b16_latency_ecdf.png")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    strip(ax, [(LABEL[k], g[k], COL[k[0]]) for k in order])
    ax.set_title("Serving cold start, batch 16: latency per request (log scale)")
    savefig(fig, "05_x1_b16_latency_strip.png")

    l1c, l2c = np.median(g[("L1", "cold")]), np.median(g[("L2", "cold")])
    pm = np.median(pull) * 1000
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    labels = ["L1 cold (measured)", "L2 cold + pull_s", "L2 cold (measured)"]
    ax.barh(labels[2], l2c, color=COL["L2"])
    ax.barh(labels[1], l2c, color=COL["L2"])
    ax.barh(labels[1], pm, left=l2c, color="#E69F00", label="image pull (median pull_s)")
    ax.barh(labels[0], l1c, color=COL["L1"])
    for y, v in zip(labels, [l1c, l2c + pm, l2c]):
        ax.annotate(f"{v:.0f} ms", (v + 60, y), va="center", fontsize=9)
    ax.set_xlim(0, 8200)
    ax.set_xlabel("median latency [ms]")
    ax.set_title("Serving, batch 16: the L1 – L2 gap equals the measured image pull")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    savefig(fig, "06_x1_b16_pull_explains_gap.png")
    return md, md_pull, dict(l1=l1c, l2=l2c, pull=pm)


# ----------------------------------------------------------------------------------------------- training x2
X2_PHASES = [("send_to_process_s", "send → process start"), ("imports_s", "imports"),
             ("to_load_data_s", "process → load-data start"), ("load_data_s", "load data"),
             ("to_train_s", "load data → train start"), ("send_to_train_s", "send → train start (total)"),
             ("pull_s", "image pull (pull_s)")]


def section_x2():
    data = {lv: read(p / "x2.csv") for lv, p in RUN_X2.items()}
    md = {}
    for lv, rows in data.items():
        sel = []
        for key, label in X2_PHASES:
            v = [float(r[key]) for r in rows if r.get(key, "") != ""]
            if v:
                sel.append((label, v))
        md[lv] = table(sel, "s", 2, f"t5_x2_{lv.lower()}_phases", "Phase")

    # median stacked breakdown per level
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    keys = ["send_to_process_s", "imports_s", "to_load_data_s", "load_data_s"]
    names = ["send → process start", "imports", "process → load-data start", "load data"]
    levels = ["L1", "L2", "WARMPOD"]
    med = {k: [np.median([float(r[k]) for r in data[lv]]) for lv in levels] for k in keys}
    cols = ["#999999", "#E69F00", "#56B4E9", COL["L2"]]
    tot = stacked_bars(ax, levels, [(n, med[k]) for n, k in zip(names, keys)], cols)
    for y, t in zip(levels, tot):
        ax.annotate(f"Σ medians {t:.2f} s", (t + 0.15, y), va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("median seconds from message / exec to train start")
    ax.set_title("Training cold start: median phase breakdown by level (x2)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    savefig(fig, "07_x2_phase_breakdown.png")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    strip(ax, [(lv, [float(r["send_to_train_s"]) for r in data[lv]], COL[lv]) for lv in levels], log=False,
          ylabel="send → train start [s]", dec=2)
    ax.set_title("Training cold start: send → train start per rep (x2)")
    savefig(fig, "08_x2_send_to_train_strip.png")

    # L1 per-rep decomposition with pod events (message -> pod created, pull)
    created = {}
    for e in read(RUN_X2["L1"] / "podevents.csv"):
        if e["event"] == "created":
            created.setdefault(e["pod"], float(e["t"]))
    rows = []
    for r in data["L1"]:
        ts, sp, pull = float(r["t_send"]), float(r["send_to_process_s"]), float(r["pull_s"])
        m = created[r["pod"]] - ts
        rows.append(dict(rep=int(r["rep"]), m=m, pull=pull, other=sp - m - pull,
                         imports=float(r["imports_s"]), data=float(r["to_load_data_s"]) + float(r["load_data_s"])))
    names = [("m", "message → pod created (KEDA)"), ("pull", "image pull"), ("other", "container start (rest)"),
             ("imports", "imports"), ("data", "data load")]
    md_l1 = table([(n, [x[k] for x in rows]) for k, n in names] +
                  [("total send → train start", [float(r["send_to_train_s"]) for r in data["L1"]])],
                  "s", 2, "t6_x2_l1_decomposition", "Phase")
    fig, ax = plt.subplots(figsize=(9, 6.2))
    stacked_bars(ax, [f"rep {x['rep']}" for x in rows], [(n, [x[k] for x in rows]) for k, n in names],
                 ["#999999", "#E69F00", "#56B4E9", COL["L1"], COL["L2"]])
    ax.invert_yaxis()
    ax.set_xlabel("seconds from message sent")
    ax.set_title("Training cold start, L1: per-rep decomposition (x2-L1)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8)
    ax.grid(axis="y", visible=False)
    savefig(fig, "09_x2_l1_per_rep.png")
    return md, md_l1


def build_document():
    """results_analysis.template.md + tables/*.md -> results_analysis.md ({table_stem} placeholders)."""
    import re
    doc = (HERE / "results_analysis.template.md").read_text()
    for p in TAB.glob("*.md"):
        doc = doc.replace("{" + p.stem + "}", p.read_text().strip())
    left = re.findall(r"\{t\d_[a-z0-9_]+\}", doc)
    assert not left, f"unfilled table placeholders: {left}"
    (HERE / "results_analysis.md").write_text(doc)


if __name__ == "__main__":
    section_x1_b1()
    section_x1_b16()
    section_x2()
    build_document()
    print("figures:", *sorted(p.name for p in FIG.glob("*.png")), sep="\n  ")
    print("tables:", *sorted(p.name for p in TAB.glob("*.md")), sep="\n  ")
