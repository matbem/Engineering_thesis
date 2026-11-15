#!/usr/bin/env python3
"""Open-loop load generator (plan-campaign CP3): Poisson arrivals, sends never wait for responses.

A profile is a list of segments {rate_rps, duration_s | n_requests, label, ...extra columns}. Inter-arrival
times of each segment are drawn from random.Random(seed).expovariate(rate), so a profile + seed always gives
the same schedule. Every request is its own asyncio task, fired at its scheduled time whether or not earlier
requests have been answered (hey -c is closed-loop and would hide queueing).

Per request: segment, label, rate_rps, seq, t_sched, t_send, t_recv, latency_ms, status (+ extra columns).
Whether a request was cold is decided afterwards from podevents.csv (cold_flags below), not from latency.

  python experiments/lib/loadgen.py --rate 3 --duration-s 60 --out /tmp/x   # quick check, prints rate + KS test
"""
import argparse
import asyncio
import bisect
import csv
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

COLUMNS = ["segment", "label", "rate_rps", "seq", "t_sched", "t_send", "t_recv", "latency_ms", "status", "burnin"]


@dataclass
class Segment:
    rate_rps: float
    duration_s: float | None = None
    n_requests: int | None = None
    label: str = ""
    # x3a burn-in: one request at the segment start, and the Poisson arrivals start only once it has returned.
    # Started together, arrivals during the burn-in's own cold start were counted as cold (rehearsal 2026-11-08:
    # 3/3 cold at lambda*W = 4, expected 2%). n_requests includes the burn-in.
    burnin: bool = False
    extra: dict = field(default_factory=dict)  # copied into every row (point, lw, run, ...)


def schedule(segment, rng):
    """Offsets (s) of the Poisson arrivals from the start of the segment's Poisson process (after the burn-in,
    which is not included). Duration-bound: all arrivals < duration_s. Count-bound: exactly n_requests arrivals
    (minus the burn-in). Returns (offsets, length): count-bound segments end at their last arrival."""
    n = None if segment.n_requests is None else segment.n_requests - int(segment.burnin)
    offsets, t = [], 0.0
    while True:
        if n is not None and len(offsets) >= n:
            return offsets, offsets[-1] if offsets else 0.0
        t += rng.expovariate(segment.rate_rps)
        if segment.duration_s is not None and t >= segment.duration_s:
            return offsets, segment.duration_s
        offsets.append(t)


class Sender:
    def __init__(self, ip, port, host, path="/v1/models/eurosat:predict", timeout_s=300):
        self.url = f"http://{ip}:{port}{path}"
        self.headers = {"Host": host, "Content-Type": "application/json"}
        self.client = httpx.AsyncClient(timeout=timeout_s, limits=httpx.Limits(max_connections=1000,
                                                                               max_keepalive_connections=100))

    async def post(self, body):
        t_send, t0 = time.time(), time.perf_counter_ns()
        try:
            status = (await self.client.post(self.url, content=body, headers=self.headers)).status_code
        except httpx.HTTPError as e:
            print(f"request failed: {e!r}", flush=True)
            status = 0
        return t_send, time.time(), (time.perf_counter_ns() - t0) / 1e6, status

    async def close(self):
        await self.client.aclose()


async def run_profile(sender, body, segments, seed, on_row):
    """Fires every scheduled request at its time; on_row(dict) is called as each one completes. Segments run
    back to back; a burn-in request is awaited before its segment's Poisson arrivals are scheduled."""
    tasks = []

    async def sleep_until(t):
        delay = t - time.time()
        if delay > 0:
            await asyncio.sleep(delay)

    async def fire(i, seq, t_sched):
        seg = segments[i]
        t_send, t_recv, latency_ms, status = await sender.post(body)
        on_row(dict(segment=i, label=seg.label, rate_rps=seg.rate_rps, seq=seq, t_sched=round(t_sched, 3),
                    t_send=round(t_send, 3), t_recv=round(t_recv, 3), latency_ms=round(latency_ms, 3),
                    status=status, burnin=int(seg.burnin and seq == 0), **seg.extra))

    start = time.time() + 0.5
    for i, seg in enumerate(segments):
        offsets, length = schedule(seg, random.Random(f"{seed}-{i}"))
        if seg.burnin:
            await sleep_until(start)
            await fire(i, 0, start)
            start = time.time()
        for seq, offset in enumerate(offsets, int(seg.burnin)):
            await sleep_until(start + offset)
            tasks.append(asyncio.create_task(fire(i, seq, start + offset)))
        start += length
    await asyncio.gather(*tasks)


def run(sender_args, body, segments, seed, on_row):
    async def main():
        sender = Sender(*sender_args)
        try:
            await run_profile(sender, body, segments, seed, on_row)
        finally:
            await sender.close()
    asyncio.run(main())


def poisson_check(t_send, rate):
    """Achieved rate and KS test of the send-time inter-arrivals against Exp(rate)."""
    from scipy import stats
    t = sorted(t_send)
    gaps = [b - a for a, b in zip(t, t[1:])]
    achieved = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else float("nan")
    p = stats.kstest(gaps, "expon", args=(0, 1 / rate)).pvalue if len(gaps) > 2 else float("nan")
    return achieved, p


# --- cold flag from podwatch (CP3.4) ------------------------------------------------------------------
def ready_intervals(podevents_rows, namespace="models"):
    """[(t_ready, t_not_ready)] of every predictor pod. A pod stops counting at its first terminating /
    not_ready / deleted event (podwatch.py); a pod still Ready at the end of the file counts until +inf."""
    pods = {}
    for r in podevents_rows:
        if r["namespace"] != namespace or not r["pod"]:
            continue
        p = pods.setdefault(r["pod"], {})
        p.setdefault(r["event"], float(r["t"]))
    out = []
    for p in pods.values():
        if "ready" not in p:
            continue
        # Knative can delete a pod before it is Ready: kubelet then still reports Ready a moment after the
        # deletionTimestamp (podwatch stamps terminating first). Such a pod never served; without this check
        # it would count as Ready until not_ready, ~30 s of drain.
        if any(e in p and p[e] < p["ready"] for e in ("terminating", "deleted")):
            continue
        ends = [p[e] for e in ("terminating", "not_ready", "deleted") if e in p and p[e] >= p["ready"]]
        out.append((p["ready"], min(ends) if ends else math.inf))
    return sorted(out)


def cold_flags(t_sends, intervals):
    """1 if no predictor pod was Ready at t_send."""
    starts = [a for a, _ in intervals]
    flags = []
    for t in t_sends:
        k = bisect.bisect_right(starts, t)
        flags.append(int(not any(a <= t < b for a, b in intervals[:k])))
    return flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--duration-s", type=float, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from core import request_body, serving_target
    target = serving_target()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(a.out / "samples.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()

        def on_row(row):
            rows.append(row)
            writer.writerow(row)
            f.flush()
        run((target.ip, target.port, target.host), request_body(), [Segment(a.rate, duration_s=a.duration_s)],
            a.seed, on_row)
    achieved, p = poisson_check([r["t_send"] for r in rows], a.rate)
    ok = sum(r["status"] == 200 for r in rows)
    print(f"{len(rows)} requests, {ok} ok, achieved {achieved:.3f} req/s (target {a.rate}), KS p = {p:.3f}")


if __name__ == "__main__":
    main()
