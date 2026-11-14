#!/usr/bin/env python3
"""VPA-formula baseline (plan-vertical-resize VR6) -> static condition S-vpa of X7.

Upstream VPA is not installed: ScaledJob creates a new Job name per trigger, so there is no stable targetRef
(docs/spikes.md VR0.5). Its recommender formula is reproduced here from Prometheus history of past trainer pods,
train phase only:

  CPU    target = p90 of 1 m usage samples x 1.15 (safety margin); lower = p50 x 1.15; upper = p95 x 1.15
  memory target = peak working set x 1.15

VPA keeps decaying histograms (CPU half-life 24 h). All samples here fall within hours to a few days of each
other, so they are weighted equally; the difference is noted, not modelled.

Structural limit (the argument for a throughput-based controller): on a pod pinned at its CPU limit, usage
is capped by that limit, so p90 x 1.15 can never recommend much more than limit x 1.15, however much faster
the Job would run with more cores. The output reports target / limit to make this visible.

  python experiments/x7/vpa_baseline.py [--days 14] [--cpu-limit 2] [--min-train-s 300] [--out DIR]
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
MARGIN = 1.15
SEL = 'namespace="pipeline",pod=~"eurosat-train-.*",container=""'
Q_WINDOWS = ('max by (pod) (max_over_time(eurosat_phase_start_timestamp{phase="train"}[%s])) '
             'and on (pod) max by (pod) (max_over_time(eurosat_phase_end_timestamp{phase="train"}[%s]))')
Q_END = 'max by (pod) (max_over_time(eurosat_phase_end_timestamp{phase="train"}[%s]))'
Q_LIMIT = 'max by (pod) (max_over_time(kube_pod_container_resource_limits{namespace="pipeline",container="train",resource="cpu"}[%s]))'
Q_CPU = f'sum by (pod) (rate(container_cpu_usage_seconds_total{{{SEL},pod="%s"}}[1m]))'
Q_MEM = f'sum by (pod) (container_memory_working_set_bytes{{{SEL},pod="%s"}})'
QUERIES = {"windows": Q_WINDOWS, "end": Q_END, "limit": Q_LIMIT, "cpu": Q_CPU, "memory": Q_MEM}


def prom(path, **params):
    url = f"{PROM}/api/v1/{path}?" + urllib.parse.urlencode(params)
    body = json.load(urllib.request.urlopen(url, timeout=60))
    if body["status"] != "success":
        raise SystemExit(body)
    return body["data"]["result"]


def by_pod(result):
    return {r["metric"]["pod"]: float(r["value"][1]) for r in result}


def samples(query, pod, start, end):
    """10 s samples inside [start, end]; the first minute is left out, the 1 m rate still sees load_data there."""
    res = prom("query_range", query=query % pod, start=start + 60, end=end, step="10s")
    return np.array([float(v) for _, v in res[0]["values"]]) if res else np.array([])


def main():
    global PROM
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prometheus", default="http://localhost:9090")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--cpu-limit", type=float, default=2.0, help="only pods that ran with this CPU limit")
    ap.add_argument("--min-train-s", type=float, default=300, help="skip bench Jobs (BENCH_MAX_STEPS)")
    ap.add_argument("--last", type=int, default=20, help="newest N matching pods")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/x7/results" / f"vpa-baseline-{time.strftime('%Y%m%d-%H%M%S')}")
    a = ap.parse_args()
    PROM = a.prometheus
    rng = f"{a.days}d"
    starts = by_pod(prom("query", query=Q_WINDOWS % (rng, rng)))
    ends = by_pod(prom("query", query=Q_END % rng))
    limits = by_pod(prom("query", query=Q_LIMIT % rng))
    pods = [p for p in starts if p in ends and ends[p] - starts[p] >= a.min_train_s
            and abs(limits.get(p, -1) - a.cpu_limit) < 1e-6]
    pods = sorted(pods, key=lambda p: starts[p])[-a.last:]
    if len(pods) < 5:
        raise SystemExit(f"only {len(pods)} matching trainer pods in the last {a.days} days (need >= 5)")

    cpu_all, per_pod = [], []
    for p in pods:
        cpu = samples(Q_CPU, p, starts[p], ends[p])
        mem = samples(Q_MEM, p, starts[p], ends[p])
        cpu_all.append(cpu)
        per_pod.append(dict(pod=p, train_start=starts[p], train_s=round(ends[p] - starts[p], 1), n_samples=len(cpu),
                            cpu_p50=round(float(np.percentile(cpu, 50)), 3), cpu_p90=round(float(np.percentile(cpu, 90)), 3),
                            cpu_max=round(float(cpu.max()), 3), mem_peak_bytes=int(mem.max()) if len(mem) else None))
    cpu = np.concatenate(cpu_all)
    mem_peak = max(r["mem_peak_bytes"] or 0 for r in per_pod)
    p50, p90, p95 = (float(np.percentile(cpu, q)) for q in (50, 90, 95))
    out = {
        "pods": len(pods), "samples": int(len(cpu)), "cpu_limit_observed": a.cpu_limit,
        "cpu": {"p50": round(p50, 3), "p90": round(p90, 3), "p95": round(p95, 3), "max": round(float(cpu.max()), 3),
                "target": round(p90 * MARGIN, 3), "lower_bound": round(p50 * MARGIN, 3), "upper_bound": round(p95 * MARGIN, 3),
                "target_over_limit": round(p90 * MARGIN / a.cpu_limit, 3),
                # Guaranteed QoS + integer threads: the static S-vpa condition uses whole cores
                "s_vpa_cores": max(1, int(round(p90 * MARGIN)))},
        "memory": {"peak_bytes": mem_peak, "target_bytes": int(mem_peak * MARGIN),
                   "target_gib": round(mem_peak * MARGIN / 2**30, 2)},
        "method": {"margin": MARGIN, "weighting": "equal (VPA: exponentially decaying, CPU half-life 24 h)",
                   "window": "train phase of each pod, first 60 s skipped", "step": "10s", "lookback": rng,
                   "min_train_s": a.min_train_s},
        "promql": QUERIES,
        "per_pod": per_pod,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "vpa_baseline.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("pods", "samples", "cpu", "memory")}, indent=2))
    print(a.out / "vpa_baseline.json")


if __name__ == "__main__":
    main()
