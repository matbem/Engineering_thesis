#!/usr/bin/env python3
"""X7: the signal chain of every controller resize, from the alert to the higher training throughput.

  .venv/bin/python experiments/x7/resize_chain.py experiments/x7/results/x7-... [--pod POD]

The X6 chain starts at a manual patch; this one starts where the real system starts, at the TrainerCpuStarved alert:

  alert fires -> vresizer decides and patches -> kubelet applies -> trainer raises its threads -> images/s is up

Sources: podevents.csv and telemetry.jsonl of the run, plus two things x7/run.py does not record. They are fetched
once and stored next to the run, so later calls need no cluster:
  vresizer.jsonl    decision log of the vresizer Deployment (kubectl logs; lost when that pod restarts)
  resize_prom.json  raw Prometheus samples per controller pod: images counter, CPU saturation, firing alert

Throughput here is the images counter scraped every 10 s (full Jobs do not log step times, as the X6 bench Jobs do).
"images/s up" is the end of the first 10 s scrape interval at the new rate, so it is an upper bound: the real switch
is up to 10 s earlier, at the thread change (X6 shows the next step is already fast). The figure draws a 20 s rate.

Writes resize_chain.csv (one row per resize) and resize_chain.png (one Job, default: the median C1 Job).
"""
import argparse
import csv
import json
import statistics
import subprocess
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROM = "http://localhost:9090/api/v1/query?"
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"  # Okabe-Ito, as in Results_analysis/make_analysis.py
RATE_SCRAPES = 2  # throughput = counter increase over this many 10 s scrapes
THRESHOLD = 0.85  # TrainerCpuStarved, manifests/platform/monitoring/trainer-resize-rules.yaml


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fetch_vresizer(run, t0, t1):
    out = subprocess.run(["kubectl", "-n", "pipeline", "logs", "deploy/vresizer", "--since=720h"],
                         capture_output=True, text=True, timeout=120, check=True).stdout
    keep = []
    for line in out.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("event") == "decision" and t0 <= d["ts"] <= t1 + 60:
            keep.append(line)
    if not keep:
        raise SystemExit("no vresizer decisions in the run window: the vresizer pod was restarted since the run")
    (run / "vresizer.jsonl").write_text("\n".join(keep) + "\n")


def fetch_prom(run, spans):
    """Raw samples (range selector at an instant = the scraped points, no interpolation)."""
    def raw(expr, t_end, seconds):
        url = PROM + urllib.parse.urlencode({"query": f"{expr}[{int(seconds)}s]", "time": t_end})
        res = json.load(urllib.request.urlopen(url, timeout=60))["data"]["result"]
        return [[float(t), float(v)] for t, v in res[0]["values"]] if res else []

    path = run / "resize_prom.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for pod, (start, end) in spans.items():
        if pod in out:
            continue
        sel, win = f'{{namespace="pipeline",pod="{pod}"}}', end - start + 90
        out[pod] = {"images": raw(f"eurosat_train_images_total{sel}", end + 30, win),
                    "saturation": raw(f"trainer:cpu_saturation:rate2m{sel}", end + 30, win),
                    "firing": raw(f'ALERTS{{alertname="TrainerCpuStarved",alertstate="firing",pod="{pod}"}}',
                                  end + 30, win)}
        if not out[pod]["images"]:
            raise SystemExit(f"Prometheus has no samples for {pod} (retention, or no port-forward on :9090)")
    path.write_text(json.dumps(out))


def rate(images, n=RATE_SCRAPES):
    """[(t, images/s)] over n scrapes, stamped at the end of the window."""
    return [(images[i][0], (images[i][1] - images[i - n][1]) / (images[i][0] - images[i - n][0]))
            for i in range(n, len(images))]


def iso(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def chain(run):
    every = read(run / "x7.csv")
    jobs = [r for r in every if r["controller"] in ("True", "1", "true")]
    events = read(run / "podevents.csv")
    tel = [json.loads(x) for x in (run / "telemetry.jsonl").read_text().splitlines()]
    spans = {}
    for j in every:  # static Jobs too: the figure draws them as the reference
        ts = [float(e["t"]) for e in events if e["pod"] == j["pod"] and e["event"] in ("container_start", "container_end")]
        spans[j["pod"]] = (min(ts), max(ts))
    if not (run / "vresizer.jsonl").exists():
        fetch_vresizer(run, min(s for s, _ in spans.values()), max(e for _, e in spans.values()))
    have = json.loads((run / "resize_prom.json").read_text()) if (run / "resize_prom.json").exists() else {}
    if set(spans) - set(have):
        fetch_prom(run, spans)
    decisions = [json.loads(x) for x in (run / "vresizer.jsonl").read_text().splitlines()]
    prom = json.loads((run / "resize_prom.json").read_text())

    rows = []
    for j in jobs:
        pod = j["pod"]
        train = next(t for t in tel if t["pod"] == pod and t["telemetry"] == "phase" and t["phase"] == "train")
        patches = sorted(float(e["t"]) for e in events if e["pod"] == pod and e["event"] == "spec_cpu")[1:]
        done = sorted(float(e["t"]) for e in events if e["pod"] == pod and e["event"] == "resizecompleted")
        threads = sorted((t for t in tel if t["pod"] == pod and t["telemetry"] == "threads" and t.get("old")),
                         key=lambda t: t["ts"])
        dec = sorted((d for d in decisions if d["pod"] == pod and d["action"] == "resize"), key=lambda d: d["ts"])
        ips = rate(prom[pod]["images"])
        for i, d in enumerate(dec):
            t_alert, t_dec = iso(d["alert_starts_at"]), d["ts"]
            t_patch = min(patches, key=lambda t: abs(t - t_dec))
            thr = next((t for t in threads if t["new"] == d["cpu_to"]), None)
            t_next = dec[i + 1]["ts"] if i + 1 < len(dec) else train["end"]
            prev = threads[threads.index(thr) - 1]["ts"] if thr and threads.index(thr) else train["start"]
            # steady rates: windows that lie fully before the patch / fully after the thread change
            before = [v for t, v in ips if prev + 10 * RATE_SCRAPES + 10 <= t <= t_patch]
            after = [v for t, v in ips if thr and thr["ts"] + 10 * RATE_SCRAPES <= t <= t_next]
            row = dict(condition=j["condition"], rep=j["rep"], pod=pod, cpu_from=int(d["cpu_from"]), cpu_to=d["cpu_to"],
                       t_train_start=round(train["start"], 3), t_alert=round(t_alert, 3), t_decision=round(t_dec, 3),
                       t_patch=round(t_patch, 3),
                       starved_to_alert_s=round(t_alert - prev, 1),  # since the pod got its current size
                       alert_to_decision_s=round(t_dec - t_alert, 2),
                       decision_to_patch_s=d.get("patch_s"),
                       patch_to_completed_s=round(min((t for t in done if t >= t_patch - 1), default=np.nan) - t_patch, 2),
                       patch_to_threads_s=round(thr["ts"] - t_patch, 2) if thr else "",
                       ips_before=round(statistics.median(before), 2) if before else "",
                       ips_after=round(statistics.median(after), 2) if after else "")
            if before and after:
                b, a = statistics.median(before), statistics.median(after)
                level = (a + b) / 2
                # End of the first single scrape interval (10 s) that is nearer the new rate than the old one, the
                # next one too. Half-way, not 90 %: one interval holds only 3-10 batches of 16 images, so its rate
                # is too coarse for a 90 % mark. The true moment lies up to one scrape interval before this stamp.
                fine = rate(prom[pod]["images"], 1)
                hit = next((t for k, (t, v) in enumerate(fine) if t > t_patch and v >= level
                            and all(v2 >= level for _, v2 in fine[k:k + 2])), None)
                if hit:
                    row.update(patch_to_ips_up_s=round(hit - t_patch, 1), alert_to_ips_up_s=round(hit - t_alert, 1))
            rows.append(row)
    cols = ["condition", "rep", "pod", "cpu_from", "cpu_to", "t_train_start", "t_alert", "t_decision", "t_patch",
            "starved_to_alert_s", "alert_to_decision_s", "decision_to_patch_s", "patch_to_completed_s",
            "patch_to_threads_s", "patch_to_ips_up_s", "alert_to_ips_up_s", "ips_before", "ips_after"]
    with open(run / "resize_chain.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    return rows, prom, events, tel


def summary(rows):
    keys = [("starved_to_alert_s", "pod at this size -> alert fires"), ("alert_to_decision_s", "alert -> vresizer decision"),
            ("decision_to_patch_s", "resize PATCH call"), ("patch_to_completed_s", "patch -> ResizeCompleted event"),
            ("patch_to_threads_s", "patch -> trainer raises threads"), ("patch_to_ips_up_s", "patch -> images/s up (10 s scrape)"),
            ("alert_to_ips_up_s", "alert -> images/s up (10 s scrape)")]
    print(f"\n{len(rows)} controller resizes, median (min - max) in seconds")
    for key, label in keys:
        for step in ("all", 1, 2, 3):
            v = [float(r[key]) for r in rows if r.get(key) not in ("", None) and (step == "all" or r["cpu_from"] == step)
                 and not np.isnan(float(r[key]))]
            if v:
                name = "all steps" if step == "all" else f"{step} -> {step + 1}"
                print(f"  {label:34s} {name:9s} n={len(v):2d}  {statistics.median(v):7.2f}  ({min(v):.2f} - {max(v):.2f})")


def train_phase(tel, pod):
    return next(t for t in tel if t["pod"] == pod and t["telemetry"] == "phase" and t["phase"] == "train")


def median_job(jobs, condition):
    pool = sorted((r for r in jobs if r["condition"] == condition), key=lambda r: float(r["job_s"]))
    return pool[len(pool) // 2] if pool else None


def figure(run, rows, prom, events, tel, job, statics, out):
    """job: the controller Job to draw; statics: [(x7.csv row, label)] drawn as grey reference lines."""
    pod = job["pod"]
    mine = [r for r in rows if r["pod"] == pod]
    train = train_phase(tel, pod)
    t0, t_end = train["start"], train["end"]
    refs = []
    for ref, label in statics:
        ph = train_phase(tel, ref["pod"])
        pts = [(t - ph["start"], v) for t, v in rate(prom[ref["pod"]]["images"])
               if ph["start"] + 10 * RATE_SCRAPES <= t <= ph["end"]]
        refs.append((label, pts, ph["end"] - ph["start"]))
    x_max = max([t_end - t0] + [d for _, _, d in refs]) * 1.02
    threads = {t["new"]: t["ts"] for t in tel if t["pod"] == pod and t["telemetry"] == "threads" and t.get("old")}
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False})
    fig, (a_ips, a_cpu, a_sat) = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True, height_ratios=[3, 1.3, 1.8],
                                               gridspec_kw={"hspace": 0.16})
    ips = [(t - t0, v) for t, v in rate(prom[pod]["images"]) if t0 + 10 * RATE_SCRAPES <= t <= t_end]
    for (label, pts, dur), grey in zip(refs, ("#B0B0B0", "#7E7E7E", "#4A4A4A")):
        a_ips.plot(*zip(*pts), "-", lw=1.4, color=grey, zorder=2)
        a_ips.plot([dur], [pts[-1][1]], "s", ms=6, color=grey, zorder=2)
        level = statistics.median(v for _, v in pts)
        a_ips.annotate(f"{label}: {level:.1f} img/s, training done at {dur:.0f} s", (dur, pts[-1][1]),
                       xytext=(-6, -13), textcoords="offset points", ha="right", fontsize=8.5, color=MUTED,
                       bbox=dict(fc="white", ec="none", alpha=0.85, pad=1), zorder=4)
    a_ips.plot(*zip(*ips), "-o", ms=3.5, lw=1.8, color=BLUE, zorder=3)
    a_ips.plot([t_end - t0], [ips[-1][1]], "s", ms=6, color=BLUE, zorder=3)
    room = t_end - t0 < 0.85 * x_max  # space to the right of the last point
    a_ips.annotate(f"controller: training done at {t_end - t0:.0f} s", (t_end - t0, ips[-1][1]),
                   xytext=(9, -3) if room else (-6, 9), textcoords="offset points", ha="left" if room else "right",
                   fontsize=8.5, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1), zorder=4)
    a_ips.set_ylabel("training throughput [img/s]\n(20 s rate of the scraped counter)")
    a_ips.set_ylim(0, max([v for _, v in ips] + [v for _, pts, _ in refs for _, v in pts]) * 1.62)  # head room for the per-resize notes

    cpu = sorted((float(e["t"]) - t0, int(e["detail"].split("=")[1])) for e in events
                 if e["pod"] == pod and e["event"] == "spec_cpu")
    xs, ys = [max(0, cpu[0][0])] + [t for t, _ in cpu[1:]] + [t_end - t0], [c for _, c in cpu] + [cpu[-1][1]]
    a_cpu.step(xs, ys, where="post", lw=2, color=INK)
    a_cpu.set_ylabel("CPU limit [cores]")
    a_cpu.set_yticks(range(0, max(ys) + 1))
    a_cpu.set_ylim(0, max(ys) + 0.6)
    for (x, c), x_next in zip(zip(xs, ys), xs[1:]):
        a_cpu.annotate(f"{c}", ((x + x_next) / 2, c), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)

    sat = [(t - t0, v) for t, v in prom[pod]["saturation"] if t0 <= t <= t_end]
    a_sat.plot(*zip(*sat), "-", lw=1.6, color=BLUE)
    a_sat.axhline(THRESHOLD, color=MUTED, lw=1, ls=":")
    a_sat.annotate(f"alert threshold {THRESHOLD}", (0, THRESHOLD), xytext=(4, 3), textcoords="offset points",
                   ha="left", fontsize=8.5, color=MUTED)
    a_sat.set_ylabel("CPU saturation\n(used / limit, 2 min rate)")
    a_sat.set_ylim(0, 1.15)
    a_sat.set_xlabel("seconds from the start of the training phase")

    for n, r in enumerate(mine):
        alert, patch = r["t_alert"] - t0, r["t_patch"] - t0
        thr = threads.get(r["cpu_to"])
        for ax in (a_ips, a_cpu, a_sat):
            ax.axvline(alert, color=ORANGE, lw=1.2, ls=":", label="alert fires" if not n else None)
            ax.axvline(patch, color=INK, lw=1.2, label="vresizer patches the pod" if not n else None)
            if thr:
                ax.axvline(thr - t0, color=GREEN, lw=1.2, ls="--", label="trainer raises its threads" if not n else None)
                ax.axvspan(patch, thr - t0, color="#F3E9C6", lw=0, zorder=0)
        top = a_ips.get_ylim()[1]
        text = f"{r['cpu_from']} → {r['cpu_to']} cores\nalert → patch {r['t_patch'] - r['t_alert']:.1f} s"
        if thr:
            text += f"\npatch → threads {thr - r['t_patch']:.1f} s"
        if r.get("patch_to_ips_up_s"):
            text += f"\npatch → img/s up ≤ {r['patch_to_ips_up_s']:.0f} s"
        a_ips.annotate(text, (alert, top), xytext=(-5, -3), textcoords="offset points", ha="right", va="top",
                       fontsize=8.3, linespacing=1.35)
    a_sat.legend(*a_ips.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=8.5, ncol=3)
    a_ips.set_xlim(0, x_max)
    a_ips.set_title(f"Controller from {job['start_cores']} core{'s' if job['start_cores'] != '1' else ''} against static sizing "
                    f"(X7 {job['condition']} rep {job['rep']}, {pod})", fontsize=10.5, fontweight="bold", loc="left")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--pod", help="controller Job to draw; default: per controller condition, the Job with the "
                                 "median Job time")
    a = p.parse_args()
    rows, prom, events, tel = chain(a.run)
    summary(rows)
    jobs = read(a.run / "x7.csv")
    statics = [(median_job(jobs, c), f"static {median_job(jobs, c)['start_cores']} cores")
               for c in ("S2", "S3", "Smax") if median_job(jobs, c)]
    controller = sorted({r["condition"] for r in rows})
    drawn = [next(r for r in jobs if r["pod"] == a.pod)] if a.pod else [median_job(jobs, c) for c in controller]
    print(f"\n{a.run / 'resize_chain.csv'}")
    for job in drawn:
        out = a.run / f"resize_chain_{job['condition']}.png"
        figure(a.run, rows, prom, events, tel, job, statics, out)
        print(f"{out}  ({job['pod']})")

if __name__ == "__main__":
    main()
