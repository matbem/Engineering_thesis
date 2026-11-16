#!/usr/bin/env python3
"""Regenerates every figure and table in Results_analysis/ from the raw run directories.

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

RUN_B1 = EXPERIMENTS / "x1/results/x1-L2-L3-b1-20261109-001009"
RUN_B16 = EXPERIMENTS / "x1/results/x1-L2-L1-L3-b16-20261108-232520"
RUN_X2 = {"L1": EXPERIMENTS / "x2/results/x2-L1-20261109-003357", "L2": EXPERIMENTS / "x2/results/x2-L2-20261109-002228"}
RUN_X4 = {0: EXPERIMENTS / "x4/results/x4-seed0-20261109-110034", 1: EXPERIMENTS / "x4/results/x4-seed1-20261109-120802",
          2: EXPERIMENTS / "x4/results/x4-seed2-20261109-131713"}
RUN_X5 = EXPERIMENTS / "x5/results/x5-20261107-234541"
RUN_X6 = EXPERIMENTS / "x6/results/x6-20261109-004712"
RUN_X7 = EXPERIMENTS / "x7/results/x7-20261109-005429"
RUN_X3A = EXPERIMENTS / "x3a/results/x3a-20261109-052916"
RUN_X3B = EXPERIMENTS / "x3b/results/x3b-20261109-031718"

# Okabe-Ito (colour-blind safe); one colour per level, used everywhere
COL = {"L1": "#D55E00", "L2": "#0072B2", "L3": "#009E73", "E3A": "#CC79A7"}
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
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)  # below: never on a curve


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
    levels = ["L1", "L2"]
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


COND = {"S2": "#0072B2", "Smax": "#D55E00", "C1": "#CC79A7", "C2": "#009E73"}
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


def section_x6():
    """E7: feasible (2 -> cpu_to, median over the reps) and one infeasible (2 -> 24) in-place resize.
    The timeline table is the median (min–max) of all feasible reps; the step table and the figure show the first."""
    rows = read(RUN_X6 / "x6.csv")
    feasible = [r for r in rows if r["kind"] == "feasible"]
    feas, n = feasible[0], len(feasible)
    to = int(feas["cpu_to"])
    t_patch = float(feas["t_patch"])
    ev = read(RUN_X6 / "podevents.csv")
    benches = {t["pod"]: t for t in jsonl(RUN_X6 / "telemetry.jsonl") if t["telemetry"] == "bench"}
    done = [float(e["t"]) - float(r["t_patch"]) for r in feasible for e in ev
            if e["pod"] == r["pod"] and e["event"] == "resizecompleted"]
    first_fast = [benches[r["pod"]]["step_ends"][int(r["threads_step"])] - float(r["t_patch"])
                  for r in feasible if r["threads_step"] and r["pod"] in benches]

    def stat(values, digits, bold=False):
        v = [float(x) for x in values if x not in ("", None)]
        if not v:
            return "–"
        med = f"{np.median(v):.{digits}f} s"
        med = f"**{med}**" if bold else med
        return med if len(v) == 1 else f"{med} ({min(v):.{digits}f}–{max(v):.{digits}f})"

    col = lambda key: [r[key] for r in feasible]  # noqa: E731
    bench = benches[feas["pod"]]
    ends = np.array(bench["step_ends"])
    thr_step = int(feas["threads_step"])
    md = plain_table(["Layer", "Time after patch" + (f", median (min–max), n = {n}" if n > 1 else ""), "Source"], [
        ["API accepts the patch", stat(col("patch_rtt_s"), 3), "`patch_rtt_s`"],
        [f"kubelet allocates {to} CPU", stat(col("allocated_s"), 3), "`allocated_s`"],
        [f"cgroup quota = {to} CPU", stat(col("cgroup_s"), 3), "`cgroup_s`"],
        ["`ResizeCompleted` event", stat(done, 2), "podevents"],
        [f"torch threads 2 → {to}" + (f" (step {thr_step})" if n == 1 else ""), stat(col("threads_s"), 2, bold=True),
         "`threads_s`"],
        ["first step at the new rate", stat(first_fast, 2), "telemetry `step_ends`"],
        ["5-step window ≥ 90 % of new rate", stat(col("t90_s"), 2), "`t90_s`"],
    ], "t9_x6_resize_timeline", ["l", "r", "l"])
    dt = np.diff(ends)
    steps = [[i, f"{ends[i] - t_patch:+.1f}", f"{bench['batch_size'] / dt[i - 1]:.1f}",
              f"cgroup already {to} CPU" if i == thr_step - 4 else (f"first step with {to} threads" if i == thr_step else "")]
             for i in range(thr_step - 5, thr_step + 2)]
    md_steps = plain_table(["Step", "t − patch [s]", "img/s", ""], steps, "t9_x6_steps", ["r", "r", "r", "l"])
    inf = next(r for r in rows if r["kind"] == "infeasible")
    md_inf = plain_table(["Quantity", "Value"], [
        ["Requested", f"2 → {inf['cpu_to']} CPU"],
        ["`PodResizePending` reason", inf["pending_reason"]],
        ["Time to condition", f"{float(inf['pending_s']):.3f} s"],
        ["Message", inf["pending_message"]],
        ["Throughput before / during", f"{float(inf['ips_before']):.2f} img/s, unchanged"],
        ["Restarts / Job succeeded", f"{inf['restarts']} / {'yes' if inf['job_ok'] == '1' else 'no'}"],
    ], "t9_x6_infeasible", ["l", "l"])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for r, color, name in ((inf, "#888888", f"infeasible request 2 → {inf['cpu_to']} CPU (rejected, stays at 2)"),
                           (feas, COL["L2"], f"feasible resize 2 → {to} CPU")):
        e = np.array(benches[r["pod"]]["step_ends"])
        d = np.diff(e)
        full = d > 0.6 * np.median(d)  # the last batch of an epoch is partial: batch_size / dt overstates it
        ax.plot((e[1:] - float(r["t_patch"]))[full], benches[r["pod"]]["batch_size"] / d[full], "-o", ms=3,
                lw=1.3, color=color, label=name, zorder=3 if r is feas else 2)
    thr = float(feas["threads_s"])
    ax.axvline(0, color=INK, lw=1.2)
    ax.axvline(thr, color=COL["L1"], lw=1.2, ls="--")
    ax.axvspan(0, thr, color="#F3E9C6", lw=0, zorder=0)
    top = max(18.6, float(feas["ips_after"]) * 1.25)
    ax.annotate(f"resize patch at t = 0; the cgroup quota is {to} CPU after {float(feas['cgroup_s']):.2f} s", (0, 3.2),
                xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=8.5)
    ax.annotate(f"torch switches to {to} threads\nafter {thr:.2f} s (quota re-read every 10 steps)", (thr, top),
                xytext=(5, 0), textcoords="offset points", ha="left", va="top", fontsize=8.5, color=COL["L1"])
    ax.annotate(f"{float(feas['ips_after']):.1f} img/s", (min(100, benches[feas["pod"]]["step_ends"][-1] - t_patch - 15), float(feas["ips_after"])), xytext=(0, 9),
                textcoords="offset points", fontsize=9, color=COL["L2"])
    ax.annotate(f"{float(inf['ips_before']):.1f} img/s", (100, float(inf["ips_before"])), xytext=(0, -15),
                textcoords="offset points", fontsize=9, color="#555555")
    ax.set_xlim(-30, 190)
    ax.set_ylim(0, top + 0.4)
    ax.set_xlabel("seconds from the resize patch")
    ax.set_ylabel("training throughput [img/s per step]")
    ax.set_title("In-place resize (E7): throughput per training step around the patch")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)
    savefig(fig, "14_x6_resize_throughput.png")
    return md, md_steps, md_inf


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
    fig, ax = plt.subplots(figsize=(8.5, 5))
    describe = {"S2": "S2: static 2 cores", "Smax": "Smax: static 4 cores", "C1": "C1: controller, start 1 core",
                "C2": "C2: controller, start 2 cores"}
    side = {"S2": (-12, -26, "left"), "Smax": (-12, 22, "right"), "C1": (0, -26, "center"), "C2": (14, -2, "left")}
    for c in by:
        j, res = col(c, "job_s"), col(c, "reserved_core_s")
        ax.scatter(res, j, s=26, color=COND[c], alpha=0.45, lw=0, zorder=3)
        ax.scatter(np.median(res), np.median(j), s=150, marker="D", facecolor=COND[c], edgecolor="white", lw=1.2,
                   zorder=4)
        dx, dy, ha = side[c]
        ax.annotate(f"{describe[c]}\n{np.median(j):.0f} s, {np.median(res):.0f} core·s", (np.median(res), np.median(j)),
                    xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=9, color=COND[c],
                    fontweight="bold")
    s3 = est[0]
    ax.scatter(float(s3[2]), float(s3[1]), s=150, marker="D", facecolor="none", edgecolor="#555555", lw=1.4, zorder=4)
    ax.annotate(f"S3: static 3 cores (estimated)\n{s3[1]} s, {s3[2]} core·s", (float(s3[2]), float(s3[1])),
                xytext=(-10, -6), textcoords="offset points", ha="right", va="center", fontsize=9, color="#555555")
    ax.annotate("faster and cheaper", (0.03, 0.05), xycoords="axes fraction", xytext=(0.2, 0.2),
                textcoords="axes fraction", fontsize=8.5, color="#555555", ha="center",
                arrowprops=dict(arrowstyle="->", color="#888888"))
    ax.set_xlim(940, 1225)
    ax.set_ylim(280, 545)
    ax.set_xlabel("reserved CPU per Job [core·s]")
    ax.set_ylabel("Job time [s]")
    ax.set_title("Resize controller vs static sizing (E8): Job time against reserved CPU\n"
                 "small dots = 5 Jobs per condition, diamonds = medians", fontsize=10.5)
    savefig(fig, "15_x7_time_vs_cost.png")
    return md, md_tests, md_est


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


def wilson(k, n, z=1.96):
    """95 % Wilson score interval of a proportion."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def replay_cold(sends, t_ready, service, keep):
    """Cold flags of a two-state replay of the real send times: a start takes t_ready until a pod is Ready, a
    request takes `service`, and the last pod goes away `keep` after the last response."""
    flags, ready_at, gone_at = [], None, -np.inf
    for t in sends:
        if t >= gone_at:  # nothing alive: this request starts a pod
            ready_at = t + t_ready
            flags.append(1)
            gone_at = ready_at + service + keep
        else:
            flags.append(int(t < ready_at))  # a start is still in progress: cold as well
            gone_at = max(gone_at, max(t, ready_at) + service + keep)
    return flags


def overlap(intervals, a, b):
    """Total time the intervals spend inside [a, b] (pod-seconds)."""
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in intervals)


def creation_events(created, gap=2.0):
    """Pods created within `gap` s of each other belong to one scale-up decision."""
    events = []
    for t in sorted(created):
        if events and t - events[-1][-1] < gap:
            events[-1].append(t)
        else:
            events.append([t])
    return events


def section_x3a():
    """E3a: sparse Poisson traffic, share of cold requests against exp(-lambda W), and what scale-to-zero reserves."""
    lg = loadgen_module()
    rows, pods = predictor_pods(RUN_X3A)
    ready = lg.ready_intervals(rows)
    samples = sorted(read(RUN_X3A / "samples.csv"), key=lambda r: float(r["t_send"]))
    for r, c in zip(samples, lg.cold_flags([float(r["t_send"]) for r in samples], ready)):
        r["cold"] = c
    assert all(r["status"] == "200" for r in samples)
    points = defaultdict(list)
    for r in samples:
        points[(r["window"], float(r["lw"]))].append(r)
    order = sorted(points, key=lambda k: (k[0] != "6s", k[1]))
    t_ready = st.median(e["ready"] - e["created"] for e in pods.values() if "ready" in e)
    drain = st.median(e["deleted"] - e["terminating"] for e in pods.values() if "deleted" in e and "terminating" in e)
    life = st.median(e["deleted"] - e["created"] for e in pods.values() if "deleted" in e)
    warm_ms = st.median(float(r["latency_ms"]) for r in samples if not r["cold"])
    info, keep_all = {}, defaultdict(list)
    for key in order:
        v = points[key]
        t0, t1 = float(v[0]["t_send"]), max(float(r["t_recv"]) for r in v)
        mine = [e for e in pods.values() if t0 - 1 <= e["created"] <= t1 + 1]
        events = creation_events(e["created"] for e in mine)
        recv = sorted(float(r["t_recv"]) for r in v)
        keep = []  # last response -> the last pod of a scale-up starts terminating
        for ev in events:
            ends = [min(e[x] for x in ("terminating", "not_ready") if x in e) for e in mine
                    if ev[0] <= e["created"] <= ev[-1] and "ready" in e and ("terminating" in e or "not_ready" in e)]
            before = [t for t in recv if ends and t <= max(ends)]
            if before:
                keep.append(max(ends) - before[-1])
        in_progress, last_recv = 0, float(v[0]["t_recv"])
        for r in v[1:]:
            in_progress += int(r["cold"] and float(r["t_send"]) < last_recv)
            last_recv = max(last_recv, float(r["t_recv"]))
        info[key] = dict(v=v, t0=t0, t1=t1, mine=mine, events=events, keep=keep, in_progress=in_progress)
        if key[1] <= 1:  # at dense traffic the pods rarely idle out, so the keep-alive is not observable
            keep_all[key[0]] += keep
    keep_med = {w: st.median(k) for w, k in keep_all.items()}

    body, cost, fig_pts = [], [], []
    for key in order:
        window, lw = key
        d = info[key]
        v, nb = d["v"], [r for r in d["v"] if r["burnin"] == "0"]
        n, k = len(nb), sum(r["cold"] for r in nb)
        lo, hi = wilson(k, n)
        model = np.exp(-lw)
        sends = [float(r["t_send"]) for r in v]
        rp = sum(replay_cold(sends, t_ready, warm_ms / 1000, keep_med[window])[1:])
        rate = float(v[0]["rate_rps"])
        achieved = (n - 1) / (float(nb[-1]["t_send"]) - float(nb[0]["t_send"]))
        cold_ms = [float(r["latency_ms"]) for r in nb if r["cold"]]
        body.append([f"{lw:g}", window, v[0]["w_s"], f"{rate:.4f}", f"{achieved:.4f}", n, k, f"{k / n:.2f}",
                     f"{lo:.2f} – {hi:.2f}", f"{model:.2f}", "yes" if lo <= model <= hi else "**no**",
                     f"{rp} ({rp / n:.2f})", f"{st.median(cold_ms):.0f}" if cold_ms else "–",
                     f"{st.median(float(r['latency_ms']) for r in nb if not r['cold']):.0f}"])
        dur = d["t1"] - d["t0"]
        exist = sum(e.get("deleted", d["t1"]) - e["created"] for e in d["mine"])
        rdy = overlap([(a, b) for a, b in ready if d["t0"] - 1 <= a <= d["t1"] + 1], d["t0"], d["t1"] + 60)
        per_ev = len(d["mine"]) / len(d["events"])
        cost.append([f"{lw:g}", window, len(d["events"]), len(d["mine"]), f"{per_ev:.2f}", d["in_progress"],
                     f"{st.median(d['keep']):.1f}", f"{rdy / len(v):.1f}", f"{exist / len(v):.1f}",
                     f"{dur / len(v):.1f}", f"{exist / dur:.2f}"])
        fig_pts.append(dict(lw=lw, window=window, p=k / n, lo=lo, hi=hi, replay=rp / n, rate=len(v) / dur,
                            exist=exist / len(v), ready=rdy / len(v)))
    md = plain_table(["λW (nominal)", "Window", "W assumed [s]", "Rate target [req/s]", "Rate achieved [req/s]", "n",
                      "Cold", "Cold share", "95 % CI (Wilson)", "e^(−λW)", "Model in CI", "Replay model: cold (share)",
                      "Cold latency median [ms]", "Warm latency median [ms]"], body, "t11_x3a_points",
                     align=["r", "l"] + ["r"] * 12)
    md_cost = plain_table(["λW (nominal)", "Window", "Scale-ups from zero or under load", "Pods created",
                           "Pods per scale-up", "Cold requests during a start in progress",
                           "Keep-alive after last response, median [s]", "Ready pod·s per request",
                           "Existing pod·s per request", "Standing pod (minReplicas 1): pod·s per request",
                           "Mean existing pods"], cost, "t11_x3a_cost", align=["r", "l"] + ["r"] * 9)
    md_const = plain_table(["Quantity", "Median"], [
        ["Pod created → Ready [s]", f"{t_ready:.2f}"],
        ["Warm request latency, batch 16 [ms]", f"{warm_ms:.0f}"],
        ["Last response → last pod terminating, 6 s window [s]", f"{keep_med['6s']:.1f}"],
        ["Last response → last pod terminating, 60 s window [s]", f"{keep_med['60s']:.1f}"],
        ["Pod terminating → deleted [s]", f"{drain:.1f}"],
        ["Pod lifetime, created → deleted [s]", f"{life:.1f}"],
    ], "t11_x3a_constants")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = np.logspace(np.log10(0.18), np.log10(5.5), 200)
    ax.plot(xs, np.exp(-xs), "--", color="#666666", lw=1.6, label="model e^(−λW) with the assumed W")
    for window, color, marker, name in (("6s", COL["L2"], "o", "measured, 6 s window"),
                                        ("60s", COL["L1"], "s", "measured, 60 s window (control point)")):
        pts = [p for p in fig_pts if p["window"] == window]
        shift = 1.07 if window == "60s" else 1.0  # the control point shares λW = 1: nudge it to stay readable
        ax.errorbar([p["lw"] * shift for p in pts], [p["p"] for p in pts],
                    yerr=[[p["p"] - p["lo"] for p in pts], [p["hi"] - p["p"] for p in pts]], fmt=marker, color=color,
                    ms=7, capsize=4, lw=1.5, label=f"{name}, 95 % Wilson interval", zorder=3)
        ax.scatter([p["lw"] * shift for p in pts], [p["replay"] for p in pts], marker="D", s=46, facecolor="white",
                   edgecolor=color, lw=1.4, zorder=4,
                   label="replay of the real send times (measured keep-alive)" if window == "6s" else None)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1)
    ax.set_xlabel("λW (nominal: arrival rate × assumed keep-alive W)")
    ax.set_ylabel("share of cold requests")
    ax.set_title("Sparse Poisson traffic (E3a): share of cold requests, n = 60 per point")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8.5)
    savefig(fig, "17_x3a_cold_share.png")
    copy_figure(RUN_X3A / "quickcheck.png", "20_x3a_quickcheck.png")
    return md, md_cost, md_const, fig_pts, warm_ms / 1000


def section_x3b(x3a_pts, service_s):
    """E3b: staircase of rates 0 -> saturation -> 0, three runs."""
    lg = loadgen_module()
    rows, pods = predictor_pods(RUN_X3B)
    ready = lg.ready_intervals(rows)
    exist = [(e["created"], e.get("deleted", np.inf)) for e in pods.values()]
    samples = read(RUN_X3B / "samples.csv")
    for r, c in zip(samples, lg.cold_flags([float(r["t_send"]) for r in samples], ready)):
        r["cold"] = c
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
    a2.scatter([p["rate"] for p in x3a_pts if p["window"] == "6s"], [p["exist"] for p in x3a_pts if p["window"] == "6s"],
               marker="s", s=42, facecolor=COL["E3A"], edgecolor=COL["E3A"], zorder=3,
               label="scale to zero, existing pods (E3a, 6 s window)")
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlabel("request rate λ [req/s]")
    a2.set_ylabel("pod·seconds per request")
    a2.set_title("What each request reserves")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8)
    fig.tight_layout()
    savefig(fig, "19_x3b_pods_and_cost.png")
    copy_figure(RUN_X3B / "quickcheck.png", "21_x3b_quickcheck.png")
    return md, md_runs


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
    section_x1_b1()
    section_x1_b16()
    section_x2()
    section_x4()
    section_x5()
    section_x6()
    section_x7()
    _, _, _, x3a_points, service = section_x3a()
    section_x3b(x3a_points, service)
    build_document()
    print("figures:", *sorted(p.name for p in FIG.glob("*.png")), sep="\n  ")
    print("tables:", *sorted(p.name for p in TAB.glob("*.md")), sep="\n  ")
