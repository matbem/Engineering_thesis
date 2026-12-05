"""Online evaluation monitor: scores blocks of live traffic, decides on the canary, requests retraining.

The driver replays each block against the URLs from GET /targets and posts per-image outcomes. On
POST /block_done the monitor compares champion and candidate on that same block (paired McNemar exact
test + p95 latency SLO), then publishes a retrain message if the serving model has fallen behind.

Which model is champion / candidate comes from the MLflow Model Registry (registry.py); a registry error fails the
request, it never reads as "no champion". Each promote / rollback is tagged on the candidate's model version and
logged as a run in the eurosat-decisions experiment. The monitor's own working state is in MinIO, bucket
STATE_BUCKET: <REGISTERED_MODEL>/monitor_state.json and <REGISTERED_MODEL>/records/, so a restart loses nothing.
"""
import json
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import boto3
import numpy as np
import pika
from botocore.config import Config
from fastapi import FastAPI
from prometheus_client import Gauge, make_asgi_app

import compare_and_deploy as cd
import registry

STATE_BUCKET = os.getenv("STATE_BUCKET", "monitor")
RETRAIN_QUEUE = os.getenv("RETRAIN_QUEUE", "eurosat-retrain")
TAU = float(os.getenv("TAU", "0.85"))  # retrain below this live accuracy
DELTA = float(os.getenv("DELTA", "0.05"))  # ... or this far below the baseline
ALPHA = float(os.getenv("ALPHA", "0.05"))
SLO_P95_MS = float(os.getenv("SLO_P95_MS", "2000"))  # warm p95 limit of the candidate
STATE_KEY = f"{registry.NAME}/monitor_state.json"
RECORDS_PREFIX = f"{registry.NAME}/records"

s3 = boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT"), config=Config(s3={"addressing_style": "path"}))
lock = threading.Lock()

live_accuracy = Gauge("live_accuracy", "Accuracy on a block of live traffic", ["role", "block"])
live_p95 = Gauge("live_p95_latency_ms", "p95 warm request latency on a block", ["role", "block"])
live_confidence = Gauge("live_mean_confidence", "Mean max-softmax on a block; observation only", ["role", "block"])
decision_gauge = Gauge("decision", "1 promoted, 0 rejected", ["block"])
retrain_gauge = Gauge("retrain_requested", "1 if this block triggered a retrain message", ["block"])
mcnemar_b = Gauge("mcnemar_b", "Discordant pairs: candidate right, champion wrong", ["block"])
mcnemar_c = Gauge("mcnemar_c", "Discordant pairs: champion right, candidate wrong", ["block"])
mcnemar_p = Gauge("mcnemar_p", "Exact McNemar p-value of the decision on this block", ["block"])
drift_t = Gauge("drift_t", "Drift strength t of the block (driver, data/eurosat/manifest.json)", ["block", "kind"])


def drift_series(drift):
    """{"kind": "season", "t": 0.75, "base": {"kind": "haze", "t": 0.8}} -> [("season", 0.75), ("haze", 0.8)]."""
    out = []
    while drift:
        out.append((drift["kind"], float(drift.get("t", 0.0))))
        drift = drift.get("base")
    return out


def export_block(block, result):
    """Gauges of one block from its stored result: used live and to restore the gauges after a restart."""
    decision = result.get("decision")
    if decision:
        decision_gauge.labels(block).set(int(decision["promoted"]))
        mcnemar_b.labels(block).set(decision["b"])
        mcnemar_c.labels(block).set(decision["c"])
        mcnemar_p.labels(block).set(decision["p"])
    retrain_gauge.labels(block).set(int(result.get("retrain") is not None))
    for kind, t in drift_series(result.get("drift")):
        drift_t.labels(block, kind).set(t)


@asynccontextmanager
async def lifespan(_):
    """The KEDA scaler needs the queue to exist before the first retrain message."""
    if os.getenv("AMQP_URL"):
        conn = pika.BlockingConnection(pika.URLParameters(os.environ["AMQP_URL"]))
        conn.channel().queue_declare(RETRAIN_QUEUE, durable=True)
        conn.close()
    try:  # a restarted monitor shows the per-block gauges of the run again (Grafana CT/CD dashboard)
        for block, result in load_state()["blocks"].items():
            export_block(block, result)
    except Exception as e:  # noqa: BLE001 - observability only
        log("restore_gauges_failed", error=repr(e))
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


def log(event, **fields):
    print(json.dumps({"event": event, "t": round(time.time(), 3), **fields}), flush=True)


def load_state():
    """baseline: live accuracy of the champion on the first block after its promotion.
    retrain_pending: block of a published message whose model has not been deployed yet."""
    try:
        return json.loads(s3.get_object(Bucket=STATE_BUCKET, Key=STATE_KEY)["Body"].read())
    except s3.exceptions.NoSuchKey:
        return {"baseline": None, "retrain_pending": None, "blocks": {}}


def save_state(state):
    s3.put_object(Bucket=STATE_BUCKET, Key=STATE_KEY, Body=json.dumps(state).encode())


def read_models(state):
    champ = registry.read_champion()
    cand = registry.read_candidate()
    if state["retrain_pending"] in [m["block"] for m in (champ, cand) if m]:
        state["retrain_pending"] = None
    return champ, cand


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value: discordant pairs under H0 are Binomial(b + c, 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load_records(block):
    """{role: {idx: record}}. Keyed by idx, so a retried batch cannot count twice."""
    out = {}
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=STATE_BUCKET, Prefix=f"{RECORDS_PREFIX}/{block}/")
    for page in pages:
        for obj in page.get("Contents", []):
            for r in json.loads(s3.get_object(Bucket=STATE_BUCKET, Key=obj["Key"])["Body"].read()):
                out.setdefault(r["role"], {})[r["idx"]] = r
    return out


def summarize(rows):
    """Accuracy on all requests; p95 on warm ones. A cold start hits whichever revision scaled to
    zero, and the SLO judges the model, not the autoscaler (cold starts are measured separately)."""
    warm = [r["latency_ms"] for r in rows.values() if not r.get("cold_flag")]
    confidence = [r["confidence"] for r in rows.values() if r.get("confidence") is not None]
    return {"n": len(rows),
            "accuracy": sum(r["pred"] == r["label"] for r in rows.values()) / len(rows),
            "p95_ms": float(np.percentile(warm, 95)) if warm else None,
            "mean_confidence": float(np.mean(confidence)) if confidence else None}


def export_stats(role, block, stats):
    live_accuracy.labels(role, block).set(stats["accuracy"])
    if stats["p95_ms"] is not None:
        live_p95.labels(role, block).set(stats["p95_ms"])
    if stats["mean_confidence"] is not None:  # label-free drift signal: never a decision input
        live_confidence.labels(role, block).set(stats["mean_confidence"])


def compare(champ_rows, cand_rows):
    """b: candidate right, champion wrong. c: the reverse. Only images seen by both count."""
    both = champ_rows.keys() & cand_rows.keys()
    b = sum(cand_rows[i]["pred"] == cand_rows[i]["label"] and champ_rows[i]["pred"] != champ_rows[i]["label"]
            for i in both)
    c = sum(champ_rows[i]["pred"] == champ_rows[i]["label"] and cand_rows[i]["pred"] != cand_rows[i]["label"]
            for i in both)
    return {"pairs": len(both), "b": b, "c": c, "p": mcnemar_exact(b, c)}


def publish_retrain(block_key, reason, live_acc):
    msg = {"block_key": block_key, "reason": reason, "live_acc": live_acc, "t_published": round(time.time(), 3)}
    conn = pika.BlockingConnection(pika.URLParameters(os.environ["AMQP_URL"]))
    try:
        channel = conn.channel()
        channel.confirm_delivery()
        channel.queue_declare(RETRAIN_QUEUE, durable=True)
        channel.basic_publish("", RETRAIN_QUEUE, json.dumps(msg).encode(),
                              pika.BasicProperties(delivery_mode=pika.DeliveryMode.Persistent))
    finally:
        conn.close()
    log("retrain_published", **msg)


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/targets")
def targets():
    """phase is "ready" once nothing is in flight; the driver waits for it between blocks."""
    with lock:
        state = load_state()
        pending = state["retrain_pending"]
        champ, cand = read_models(state)
        if state["retrain_pending"] != pending:
            save_state(state)
    status = cd.predictor_status() if champ else {}
    urls = cd.tag_urls(status)
    pending = {"candidate_pending": cand is not None,
               "candidate_revision": status.get("latestCreatedRevision") if cand else None}
    if champ is None:
        phase = "training" if state["retrain_pending"] else "no_champion"
        return {"phase": phase, "eval_role": "none", "targets": [], **pending}
    ready = cand is not None and cd.candidate_ready(status)
    phase = "training" if state["retrain_pending"] else "candidate_starting" if cand and not ready else "ready"
    found = [{"role": "champion", "url": urls["champion"]}]
    if ready:
        found.append({"role": "candidate", "url": urls["candidate"]})
    return {"phase": phase, "eval_role": "shadow" if ready else "champion", "targets": found, **pending}


@app.post("/records")
def records(batch: dict):
    """{"block": ..., "seq": ..., "records": [...]}: one object per batch, so a retry overwrites it."""
    key = f"{RECORDS_PREFIX}/{batch['block']}/{batch['seq']}.json"
    s3.put_object(Bucket=STATE_BUCKET, Key=key, Body=json.dumps(batch["records"]).encode())
    return {"stored": len(batch["records"])}


def decide(state, block, champ, cand, champ_stats, champ_rows, cand_rows):
    """Paired comparison of the candidate trained on an earlier block, on this block."""
    stats = summarize(cand_rows)
    pair = compare(champ_rows, cand_rows)
    slo_ok = stats["p95_ms"] is None or stats["p95_ms"] <= SLO_P95_MS
    promoted = pair["b"] > pair["c"] and pair["p"] < ALPHA and slo_ok
    details = dict(evaluated_on=block, candidate_acc=stats["accuracy"], champion_acc=champ_stats["accuracy"],
                   candidate_p95_ms=stats["p95_ms"], candidate_mean_confidence=stats["mean_confidence"], **pair)
    if promoted:
        cd.promote(cand, **details)
        state["baseline"] = None  # re-measured on the first block the new champion serves
    else:
        cd.rollback(cand, **details)
    registry.log_decision(cand, champ, promoted, **details)
    export_stats("candidate", block, stats)
    return {**details, "promoted": promoted, "candidate": cand["block"], "candidate_version": cand["version"],
            "champion_version": champ["version"]}


def retrain_reason(acc, baseline):
    if acc < TAU:
        return f"accuracy {acc:.4f} < tau {TAU}"
    if baseline is not None and baseline - acc > DELTA:
        return f"accuracy {acc:.4f} more than {DELTA} below baseline {baseline:.4f}"
    return None


@app.post("/block_done")
def block_done(req: dict):
    block, block_key = req["block"], req["block_key"]
    with lock:
        state = load_state()
        if block in state["blocks"]:  # driver retry
            return state["blocks"][block]
        champ, cand = read_models(state)
        result = {"block": block, "decision": None, "retrain": None, "drift": req.get("drift")}

        if champ is None:
            if not state["retrain_pending"]:
                publish_retrain(block_key, "bootstrap", None)
                state["retrain_pending"] = Path(block_key).stem
                result["retrain"] = "bootstrap"
        else:
            rows = load_records(block)
            champ_rows, cand_rows = rows.get("champion", {}), rows.get("candidate", {})
            if not champ_rows:
                return {"error": f"no champion records for {block}"}
            stats = summarize(champ_rows)
            result["champion"] = stats
            export_stats("champion", block, stats)

            serving_acc = stats["accuracy"]
            if state["baseline"] is None:
                state["baseline"] = stats["accuracy"]
            evaluated = cand is not None and cand["block"] != block and bool(cand_rows)
            if evaluated:
                result["decision"] = decide(state, block, champ, cand, stats, champ_rows, cand_rows)
                cand = None
                if result["decision"]["promoted"]:  # the old champion's score says nothing any more
                    serving_acc = result["decision"]["candidate_acc"]

            reason = retrain_reason(serving_acc, state["baseline"])
            if reason and cand is None and not state["retrain_pending"]:
                publish_retrain(block_key, reason, serving_acc)
                state["retrain_pending"] = Path(block_key).stem
                result["retrain"] = reason

        export_block(block, result)
        state["blocks"][block] = result
        save_state(state)
        log("block_done", **result)
        return result
