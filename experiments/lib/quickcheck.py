#!/usr/bin/env python3
"""One quick figure per result directory, to judge the data right after a run (gateway.py calls it).

  experiments/lib/quickcheck.py experiments/x1/results/x1-... [more dirs]   -> <dir>/quickcheck.png + a few printed numbers

x1: latency ECDF cold vs warm per level (+ phases.png) | x2: startup phases per level, one box per phase | x3a: P_cold per point vs exp(-lambda W)
x3b: Ready pods and offered rate over time | x4: live accuracy per block | x6: resize row | x7: Job time per condition
Not the thesis figures (analysis/ makes those): quick, unstyled, nothing is fitted.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loadgen  # noqa: E402


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def ecdf(ax, values, label):
    v = np.sort(values)
    if len(v):
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", label=f"{label} (n={len(v)}, med {np.median(v):.0f})")


def x1(d, ax):
    by = defaultdict(list)
    for r in rows(d / "samples.csv"):
        if r["status"] == "200":
            by[f"{r['level']} {r['kind']} b{r['batch']}"].append(float(r["latency_ms"]))
    for k in sorted(by):
        ecdf(ax, by[k], k)
    ax.set_xscale("log")
    ax.set_xlabel("latency [ms]")
    ax.set_ylabel("ECDF")
    data = rows(d / "samples.csv")
    errors = sum(r["status"] != "200" for r in data)
    return f"non-200: {errors}" + pulls(data)


def pulls(data):
    """Image pull time of the cold starts per level: L1 must pull (seconds), L2 must not (0)."""
    by = defaultdict(list)
    for r in data:
        if r.get("pull_s") not in (None, ""):
            by[r["level"]].append(float(r["pull_s"]))
    return "".join(f"; {k} pull med {np.median(v):.2f} s" for k, v in sorted(by.items()))


NOT_PHASES = {"start_kind", "level", "rep", "pod", "owner", "block", "role", "total_s", "unaccounted_s", "image",
              "warm_hit", "runtime_merged", "unresolved"}
LEVEL_COLOR = {"L1": "#D55E00", "L2": "#0072B2", "L3": "#009E73"}


def phase_boxes(d, ax, unit="s"):
    """One box per phase and level from phases.csv (rows that carry a level: x1 and x2 runs)."""
    data = [r for r in rows(d / "phases.csv") if r.get("level")]
    levels = sorted({r["level"] for r in data})
    phases = [k for k in (data[0] if data else {}) if k not in NOT_PHASES]
    phases = [p for p in phases if any(r[p] not in ("", None) for r in data)]
    phases.sort(key=lambda p: (p == "ready_to_response") - (p in ("to_pod_created", "message_to_pod")))  # time order
    width = 0.8 / max(1, len(levels))
    for i, level in enumerate(levels):
        values = [[float(r[p]) for r in data if r["level"] == level and r[p] not in ("", None)] for p in phases]
        at = [k + (i - (len(levels) - 1) / 2) * width for k in range(len(phases))]
        keep = [(v, x) for v, x in zip(values, at) if v]
        color = LEVEL_COLOR.get(level, "gray")
        keep = [([x for x in v if x > 0], at) for v, at in keep]  # 0 (e.g. a cached image) has no place on a log axis
        keep = [(v, x) for v, x in keep if v]
        box = ax.boxplot([v for v, _ in keep], positions=[x for _, x in keep], widths=width * 0.85, patch_artist=True,
                         manage_ticks=False, showfliers=False, medianprops=dict(color="black"))
        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        for v, x in keep:  # every value as a dot: with few repetitions the box alone hides them
            ax.scatter([x] * len(v), v, s=10, color=color, edgecolor="black", linewidth=0.3, zorder=3)
        ax.plot([], [], "s", color=LEVEL_COLOR.get(level, "gray"), label=f"{level} (n={max(map(len, values), default=0)})")
    ax.set_xticks(range(len(phases)))
    ax.set_xticklabels(phases, rotation=20, ha="right", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel(f"phase duration [{unit}], log scale (0 s not drawn)")
    return "; ".join(f"{lv} total med {np.median([float(r['total_s']) for r in data if r['level'] == lv and r['total_s'] not in ('', None)] or [0]):.2f} s"
                     for lv in levels)


def x2(d, ax):
    data = rows(d / "x2.csv")
    ok = [r for r in data if r["ok"] == "1"]
    return f"ok {len(ok)}/{len(data)}{pulls(ok)}; {phase_boxes(d, ax)}"


def x3a(d, ax):
    samples = [r for r in rows(d / "samples.csv") if r["burnin"] == "0"]
    intervals = loadgen.ready_intervals(rows(d / "podevents.csv"))
    flags = loadgen.cold_flags([float(r["t_send"]) for r in samples], intervals)
    by = defaultdict(list)
    for r, c in zip(samples, flags):
        by[(float(r["lw"]), r["window"])].append(c)
    xs = np.linspace(0.1, 5, 100)
    ax.plot(xs, np.exp(-xs), "k--", label="exp(-lambda W)")
    for (lw, window), c in sorted(by.items()):
        ax.plot(lw, np.mean(c), "o" if window != "60s" else "s", label=f"lW={lw} {window}: {sum(c)}/{len(c)} cold")
    ax.set_xscale("log")
    ax.set_xlabel("lambda W")
    ax.set_ylabel("P(cold)")
    return "; ".join(f"lW={lw} {w}: {sum(c)}/{len(c)} cold (exp {np.exp(-lw):.2f})" for (lw, w), c in sorted(by.items()))


def x3b(d, ax):
    samples = rows(d / "samples.csv")
    intervals = loadgen.ready_intervals(rows(d / "podevents.csv"))
    t0 = min(float(r["t_send"]) for r in samples)
    t1 = max(float(r["t_recv"]) for r in samples) + 120
    ts = np.arange(t0, t1, 1.0)
    ax.step(ts - t0, [sum(a <= t < b for a, b in intervals) for t in ts], where="post", label="Ready pods")
    seg = defaultdict(list)
    for r in samples:
        seg[(r["run"], r["segment"])].append(float(r["t_sched"]))
    for (run, s), t in seg.items():
        rate = next(float(r["rate_rps"]) for r in samples if r["run"] == run and r["segment"] == s)
        ax.hlines(rate, min(t) - t0, max(t) - t0, colors="tab:red", label="offered req/s" if s == "0" and run == "0" else None)
    ax2 = ax.twinx()
    ok = [r for r in samples if r["status"] == "200"]
    ax2.plot([float(r["t_send"]) - t0 for r in ok], [float(r["latency_ms"]) / 1000 for r in ok], ".", ms=2, alpha=0.4, color="gray")
    ax2.set_ylabel("latency [s] (gray)")
    ax.set_xlabel("s since first request")
    errors = sum(r["status"] != "200" for r in samples)
    return f"max Ready pods {max(sum(a <= t < b for a, b in intervals) for t in ts)}, non-200: {errors}"


def x4(d, ax):
    acc = []
    for line in (d / "decisions.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "champion" in r:
            acc.append((r["block"], r["champion"]["accuracy"], (r.get("decision") or {}).get("promoted"), r.get("retrain")))
    ax.plot([a[0][-2:] for a in acc], [a[1] for a in acc], "o-", label="champion live accuracy")
    for b, a, promoted, retrain in acc:
        if promoted is not None:
            ax.annotate("P" if promoted else "R", (b[-2:], a), textcoords="offset points", xytext=(0, 6))
        if retrain:
            ax.annotate("T", (b[-2:], a), textcoords="offset points", xytext=(0, -12), color="tab:red")
    ax.set_ylabel("accuracy")
    ax.set_xlabel("block (P promoted, R rolled back, T retrain requested)")
    warnings = [r["warning"] for r in rows(d / "blocks.csv") if r.get("warning")]
    return f"blocks {len(acc)}, clock warnings {len(warnings)}"


def x6(d, ax):
    """Per-step throughput of each Job against time from its resize patch, with the resize milestones marked."""
    data = rows(d / "x6.csv")
    bench = {}
    for line in (d / "telemetry.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t.get("telemetry") == "bench":
            bench[t["pod"]] = t
    marks = [("cgroup_s", "cgroup quota applied", ":"), ("threads_s", "torch threads changed", "--"),
             ("pending_s", "PodResizePending: Infeasible", "-.")]
    notes, dropped = [], 0
    colors = {"feasible": "tab:blue", "infeasible": "tab:orange"}
    count = {k: sum(r["kind"] == k for r in data) for k in colors}
    seen = set()
    for r in data:
        b = bench.get(r["pod"])
        if not b:
            notes.append(f"{r['kind']} rep {r['rep']}: no bench telemetry")
            continue
        t_patch = float(r["t_patch"])
        ends = np.array(b["step_ends"])
        dt = np.diff(ends)
        # The last batch of an epoch is partial (< batch_size images), so batch_size / dt overstates it: drop it.
        full = dt > 0.6 * np.median(dt)
        dropped += int((~full).sum())
        ips = b["batch_size"] / dt[full]
        k = r["kind"]
        label = None if k in seen else f"{k}: 2 -> {r['cpu_to']} CPU" + (f" ({count[k]} reps)" if count[k] > 1 else "")
        seen.add(k)
        ax.plot((ends[1:] - t_patch)[full], ips, marker=".", linewidth=1, color=colors[k],
                alpha=1 if count[k] == 1 else 0.55, label=label)

    def med(kind, key):
        v = [float(r[key]) for r in data if r["kind"] == kind and r.get(key)]
        return (float(np.median(v)), min(v), max(v), len(v)) if v else None

    def show(m, unit=""):
        return f"{m[0]:.3g}{unit}" if m[3] == 1 else f"{m[0]:.3g}{unit} ({m[1]:.3g}-{m[2]:.3g})"

    for key, label, style in marks:
        for k in colors:
            m = med(k, key)
            if m:
                ax.axvline(m[0], color=colors[k], linestyle=style, linewidth=1, label=f"{k}: {label} ({show(m, ' s')})")
    if count["feasible"]:
        restarts = sum(int(r["restarts"] or 0) for r in data if r["kind"] == "feasible")
        parts = [f"{name} {show(m, unit)}" for name, key, unit in (
            ("img/s before", "ips_before", ""), ("after", "ips_after", ""), ("cgroup", "cgroup_s", " s"),
            ("threads", "threads_s", " s"), ("t90", "t90_s", " s")) if (m := med("feasible", key))]
        head = f"feasible, median (min-max) of {count['feasible']} reps: " if count["feasible"] > 1 else "feasible: "
        notes.append("\n" + head + ", ".join(parts[:2]) + f", restarts {restarts}\n" + ", ".join(parts[2:]) + "\n")
    for r in data:
        if r["kind"] == "infeasible":
            notes.append(f"infeasible: {r['pending_reason']} after {r['pending_s']} s, restarts {r['restarts']}")
    ax.axvline(0, color="black", linewidth=1, label="resize patch (t = 0)")
    ax.set_xlabel(f"time from resize patch [s]  ({dropped} partial end-of-epoch steps left out)")
    ax.set_ylabel("images/s per training step")
    ax.set_ylim(bottom=0)
    return "".join(n if n.endswith("\n") else n + "; " for n in notes).rstrip("; ")


def x7(d, ax):
    data = [r for r in rows(d / "x7.csv")]
    conds = list(dict.fromkeys(r["condition"] for r in data))
    for i, c in enumerate(conds):
        js = [float(r["job_s"]) for r in data if r["condition"] == c]
        cs = [float(r["reserved_core_s"]) for r in data if r["condition"] == c]
        ax.scatter(cs, js, label=f"{c}: med {np.median(js):.0f} s, {np.median(cs):.0f} core·s")
    ax.set_xlabel("reserved core·s (Job)")
    ax.set_ylabel("Job time [s]")
    failed = [r for r in data if r["job_ok"] != "1"]
    return f"failed Jobs: {len(failed)}; stop reasons: {sorted({r['stop_reason'] for r in data if r['stop_reason']})}"


def w(d, ax):
    data = rows(d / "w.csv")
    ax.bar(range(len(data)), [float(r["w_terminating_s"]) for r in data], label="last response -> terminating")
    ax.set_ylabel("W [s]")
    return f"median W {np.median([float(r['w_terminating_s']) for r in data]):.2f} s"


PLOTS = {"x1": x1, "x2": x2, "x3a": x3a, "x3b": x3b, "x4": x4, "x6": x6, "x7": x7, "w": w}


def main():
    for arg in sys.argv[1:]:
        d = Path(arg)
        meta = json.loads((d / "run.json").read_text())
        experiment = meta.get("experiment") or d.name.split("-")[0]
        fn = PLOTS.get(experiment)
        if not fn:
            print(f"{d.name}: no quick check for {experiment}")
            continue
        fig, ax = plt.subplots(figsize=(11, 5))
        try:
            note = fn(d, ax)
        except Exception as e:  # noqa: BLE001 - a quick check must never stop the campaign
            note = f"quick check failed: {e!r}"
        ax.set_title(f"{d.name}  {note}", fontsize=9)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(d / "quickcheck.png", dpi=110)
        plt.close(fig)
        print(f"{d / 'quickcheck.png'}  {note}")
        if experiment == "x1" and (d / "phases.csv").exists():
            fig, ax = plt.subplots(figsize=(11, 5))
            ax.set_title(f"{d.name}  pod start phases per level: {phase_boxes(d, ax)}", fontsize=9)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(d / "phases.png", dpi=110)
            plt.close(fig)
            print(d / "phases.png")


if __name__ == "__main__":
    main()
