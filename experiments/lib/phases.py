#!/usr/bin/env python3
"""Cold-start phase breakdown of a run directory -> <run>/phases.csv + a median/p95 summary.

Each row of phases.csv is one start. start_kind:
  request   serving pod started by a waiting request (phases end at the first response)
  deploy    serving pod started by a new revision, no request pending (phases end at Ready)
  training  ScaledJob pod, from the retrain message to the start of training

A phase whose two transitions podwatch saw in the same pod status update (stamps less than 5 ms apart) is left empty and named in `unresolved`;
its time sits in the phase before it, so the total stays exact.

When the autoscaler starts two pods for one cold request, the request is served by the one that is Ready first, not
the one the runner recorded (created first); such a row names the recorded pod in `reattributed_from`.

x1 and x2 runs: every row carries level and rep (joined by the pod name the runner recorded), so the phases can be
drawn as one box per phase and level. image_pull is the time the pod waited for the predictor / trainer image (the kubelet's
pull duration including waiting, 0 when it was cached); container_create is the rest of that step.

Training: runtime_start (container start seen by podwatch -> first line of train.py) is merged into imports
(runtime_merged=1) when podwatch saw the container start after the process had already started.

total_s is measured independently of the phases where possible (client-side latency for requests), so
`unaccounted_s` shows how well the breakdown explains the total.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

PULL_TIME = re.compile(r'Successfully pulled image "[^"]*" in (?:(\d+)m)?([\d.]+)(ms|s)')
# flavor -> (step that contains the pull of the workload image, substring of that image)
PULL_STEP = {"serving": ("container_prepare", "eurosat-predictor"), "training": ("image_and_create", "eurosat-trainer")}


def pull_duration(detail):
    """Seconds of a kubelet "Pulled" event message: the pull time, 0.0 for "already present", None otherwise."""
    m = PULL_TIME.search(detail)
    if m:
        minutes, value, unit = m.groups()
        return int(minutes or 0) * 60 + float(value) / (1000 if unit == "ms" else 1)
    return 0.0 if "already present" in detail else None


WAIT_TIME = re.compile(r"\((?:(\d+)m)?([\d.]+)(ms|s) including waiting\)")


def pull_wait(detail):
    """Seconds this pod waited for its image: the kubelet pulls one image at a time, so the second pod of a
    scale-up reports "in 19ms (2.195s including waiting)". Falls back to pull_duration."""
    m = WAIT_TIME.search(detail)
    if m:
        minutes, value, unit = m.groups()
        return int(minutes or 0) * 60 + float(value) / (1000 if unit == "ms" else 1)
    return pull_duration(detail)


STEPS = {  # (phase name, start stamp, end stamp), telescoping
    "serving": [("schedule", "created", "scheduled"), ("init_prepare", "scheduled", "init_start"),
                ("storage_initializer", "init_start", "init_end"), ("container_prepare", "init_end", "container_start"),
                ("model_load_to_ready", "container_start", "ready")],
    "training": [("message_to_pod", "t_published", "created"), ("schedule", "created", "scheduled"),
                 ("image_and_create", "scheduled", "container_start"), ("runtime_start", "container_start", "process_start"),
                 ("imports", "process_start", "imports_done"), ("to_load_data", "imports_done", "load_data_start"),
                 ("load_data", "load_data_start", "load_data_end"), ("to_train", "load_data_end", "train_start")],
}


def read_pods(run):
    """pod -> {first stamp of each event}, keeping the serving container separate from queue-proxy."""
    pods = defaultdict(dict)
    revisions = {}
    with open(run / "podevents.csv") as f:
        for r in csv.DictReader(f):
            t, event, detail = float(r["t"]), r["event"], r["detail"]
            if event == "revision_created":
                revisions[r["owner"]] = t
                continue
            if event.startswith("container") and detail not in ("kserve-container", "train"):
                continue
            p = pods[r["pod"]]
            p.setdefault(event, t)
            p.setdefault("namespace", r["namespace"])
            if r["owner"]:
                p.setdefault("owner", r["owner"])
            if event == "pulled":
                p.setdefault("pull_detail", detail)
                p.setdefault("pulls", []).append(detail)
    return pods, revisions


def read_cold_requests(run):
    """Unique (role, block, t_send) of cold batches with the client-side latency. x1/run.py writes
    samples.csv instead: its cold rows are used with block = level (L1/L2) and role = batch size."""
    path = run / "requests.csv"
    if not path.exists():
        samples = run / "samples.csv"
        if not samples.exists():
            return []
        with open(samples) as f:
            return [dict(block=r["level"], role=f"b{r.get('batch', '')}", t_send=float(r["t_send"]),
                         t_recv=float(r["t_recv"]), total=float(r["latency_ms"]) / 1e3, level=r["level"],
                         rep=r["rep"], pod=r.get("pod", ""))
                    for r in csv.DictReader(f) if r.get("kind") == "cold" and r.get("status") == "200"]
    found = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["cold_flag"] == "1":
                found[r["block"], r["role"], r["batch"]] = (float(r["t_send"]), float(r["t_recv"]), float(r["latency_ms"]) / 1e3)
    return [dict(block=k[0], role=k[1], t_send=v[0], t_recv=v[1], total=v[2]) for k, v in found.items()]


def pod_tags(run):
    """pod -> {level, rep} recorded by the runner: x1 l3_first rows of samples.csv (the pod minReplicas 1 started)
    and every row of x2.csv."""
    tags = {}
    for name, keep in (("samples.csv", lambda r: r.get("kind") == "l3_first"), ("x2.csv", lambda r: True)):
        if (run / name).exists():
            with open(run / name) as f:
                tags.update({r["pod"]: dict(level=r["level"], rep=r["rep"])
                             for r in csv.DictReader(f) if r.get("pod") and keep(r)})
    return tags


SAME_UPDATE_S = 0.005  # two stamps closer than this came from one pod status update


def steps(flavor, stamps):
    """Phase -> seconds. The step that pulls the workload image is split into image_pull + container_create."""
    split, image = PULL_STEP[flavor]
    pulls = [d for d in (pull_wait(x) for x in stamps.get("pulls", []) if image in x) if d is not None]
    out, unresolved = {}, []
    for name, a, b in STEPS[flavor]:
        value = round(stamps[b] - stamps[a], 3) if a in stamps and b in stamps else None
        if value is not None and 0 <= value < SAME_UPDATE_S and name != "schedule":
            # Both transitions arrived in one pod status update: the phase is not resolved, its time is in the
            # previous one. None keeps it out of the per-phase statistics. podwatch stamps every event with its
            # own time.time(), so the two stamps of one update are equal or a millisecond apart.
            value = None
            unresolved.append(name)
        if name == split:
            pull = round(max(pulls), 3) if pulls else None
            out["image_pull"] = pull
            out["container_create"] = round(value - pull, 3) if value is not None and pull is not None else value
        else:
            out[name] = value
    out["unresolved"] = " ".join(unresolved)
    return out


READY_SLACK_S = 0.5  # the pod that served may be stamped Ready this long after the response (kubelet probe lag)


def sibling_that_served(req, recorded, serving, used):
    """The autoscaler can start two pods for one cold request, 50 - 100 ms apart, and the runner records the one
    created first. The request is served by the one that is Ready first. Returns that sibling (same revision,
    created for this request, Ready no later than the response + READY_SLACK_S), or None."""
    owner = serving[recorded].get("owner")
    siblings = [n for n, p in serving.items()
                if n != recorded and n not in used and p.get("owner") == owner and "ready" in p
                and req["t_send"] - 1 <= p["created"] <= req["t_recv"] and p["ready"] <= req["t_recv"] + READY_SLACK_S]
    return min(siblings, key=lambda n: serving[n]["ready"]) if siblings else None


def serving_rows(pods, revisions, cold, tags=None):
    rows, used = [], set()
    tags = tags or {}
    serving = {n: p for n, p in pods.items() if p.get("namespace") == "models" and "created" in p}
    for req in cold:
        tag = {k: req[k] for k in ("level", "rep") if k in req}
        reattributed_from = None
        if req.get("pod") in serving:  # the runner recorded which pod served the request
            options = [req["pod"]]
            if serving[req["pod"]].get("ready", 0) > req["t_recv"] + READY_SLACK_S:  # it was not Ready yet: a sibling served
                sibling = sibling_that_served(req, req["pod"], serving, used)
                if sibling:
                    reattributed_from, options = req["pod"], [sibling]
                    print(f"reattributed {tag.get('level', '')} rep {tag.get('rep', '')}: {reattributed_from.rsplit('-', 1)[-1]}"
                          f" -> {sibling.rsplit('-', 1)[-1]} (ready {req['t_recv'] - serving[sibling]['ready']:.3f} s before response)")
        else:
            options = [n for n, p in serving.items() if n not in used and req["t_send"] - 1 <= p["created"] <= req["t_recv"]
                       and p.get("ready", req["t_recv"]) <= req["t_recv"] + 1]
        if not options:
            rows.append(dict(start_kind="request", **tag, pod="", block=req["block"], role=req["role"],
                             total_s=round(req["total"], 3), warm_hit=1))
            continue
        # Both shadow pods start together, so timing cannot tell them apart. The candidate is always
        # the newer revision.
        by_revision = sorted(options, key=lambda n: serving[n].get("owner", ""))
        name = by_revision[-1] if req["role"] == "candidate" else by_revision[0]
        used.add(name)
        p = serving[name]
        phases = steps("serving", p)
        last = {"to_pod_created": round(p["created"] - req["t_send"], 3),
                "ready_to_response": round(req["t_recv"] - p["ready"], 3) if "ready" in p else None}
        explained = sum(v for v in (*phases.values(), *last.values()) if isinstance(v, (int, float)))
        row = dict(start_kind="request", **tag, pod=name, owner=p.get("owner"), block=req["block"], role=req["role"],
                   total_s=round(req["total"], 3), unaccounted_s=round(req["total"] - explained, 3),
                   image=p.get("pull_detail", ""), **last, **phases)
        if reattributed_from:
            row["reattributed_from"] = reattributed_from
        rows.append(row)
    for name, p in serving.items():
        if name in used or "ready" not in p:
            continue
        t0 = revisions.get(p.get("owner"))
        if t0 is None or p["created"] - t0 > 30:  # a scale-up of an old revision, not a deployment
            continue
        phases = steps("serving", p)
        total = p["ready"] - t0
        last = {"to_pod_created": round(p["created"] - t0, 3)}
        explained = sum(v for v in (*phases.values(), *last.values()) if isinstance(v, (int, float)))
        rows.append(dict(start_kind="deploy", **tags.get(name, {}), pod=name, owner=p.get("owner"), total_s=round(total, 3),
                         unaccounted_s=round(total - explained, 3), image=p.get("pull_detail", ""), **last, **phases))
    return rows


def training_rows(run, pods, tags=None):
    tags = tags or {}
    path = run / "telemetry.jsonl"
    if not path.exists():
        return []
    stamps = defaultdict(dict)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            s = stamps[r["pod"]]
            if r["telemetry"] == "process":
                s.update(process_start=r["process_start"], imports_done=r["imports_done"])
            elif r["telemetry"] == "begin":
                s["block"] = r["block"]
                if (r.get("message") or {}).get("t_published"):
                    s["t_published"] = r["message"]["t_published"]
            elif r["telemetry"] == "phase" and r["phase"] == "load_data":
                s.update(load_data_start=r["start"], load_data_end=r["end"])
            elif r["telemetry"] == "phase" and r["phase"] == "train":
                s["train_start"] = r["start"]
    rows = []
    for name, s in stamps.items():
        merged = {**pods.get(name, {}), **s}
        phases = steps("training", merged)
        merged_runtime = 0
        if phases["runtime_start"] is not None and phases["runtime_start"] < 0:
            # container_start is when podwatch *saw* the status update (kubelet reports it late), so it can fall
            # after the process' own first line. Then runtime_start is not measurable: merge it into imports.
            phases["runtime_start"] = None
            phases["imports"] = round(merged["imports_done"] - merged["container_start"], 3)
            merged_runtime = 1
        total = merged["train_start"] - merged["t_published"] if {"train_start", "t_published"} <= merged.keys() else None
        rows.append(dict(start_kind="training", **tags.get(name, {}), pod=name, block=s.get("block"),
                         total_s=round(total, 3) if total is not None else None,
                         unaccounted_s=round(total - sum(v for v in phases.values() if isinstance(v, (int, float))), 3) if total is not None else None,
                         image=merged.get("pull_detail", ""), runtime_merged=merged_runtime, **phases))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    a = ap.parse_args()
    pods, revisions = read_pods(a.run)
    tags = pod_tags(a.run)
    rows = serving_rows(pods, revisions, read_cold_requests(a.run), tags) + training_rows(a.run, pods, tags)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.run / "phases.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    for kind in ("request", "deploy", "training"):
        totals = [r["total_s"] for r in rows if r["start_kind"] == kind and r.get("total_s") is not None and "warm_hit" not in r]
        if totals:
            print(f"{kind:9} n={len(totals):3d}  median {np.median(totals):7.2f} s  p95 {np.percentile(totals, 95):7.2f} s")


if __name__ == "__main__":
    main()
