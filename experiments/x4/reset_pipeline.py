#!/usr/bin/env python3
"""Start a lineage from scratch: empties the retrain queue, moves the registered model out of the way, drops the
monitor state.

The registered model (REGISTERED_MODEL, versions.env) is renamed, never deleted: with --archive to --name (x4/run.py
passes eurosat-<run id>), without it to <name>-discarded-<timestamp> if it has versions. Versions, tags, aliases and
the runs stay browsable in MLflow under the new name. Trainer and monitor keep using the fixed name, so the next block
the driver sends bootstraps a new champion (version 1 of a recreated model) on the existing ISVC.

--archive DIR also writes versions.json (every version with tags + aliases), training_runs.csv (the runs behind
those versions), decisions.csv (eurosat-decisions runs about those versions) and monitor_state.json into DIR.

Needs the port-forwards of scripts/dev-env.sh (MLflow :5000, MinIO :9000) and AWS_* credentials.
"""
import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

import boto3
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

ROOT = Path(__file__).resolve().parent.parent.parent
STATE_BUCKET = "monitor"
DECISIONS_EXPERIMENT = "eurosat-decisions"


def registered_model():
    if os.getenv("REGISTERED_MODEL"):
        return os.environ["REGISTERED_MODEL"]
    for line in (ROOT / "versions.env").read_text().splitlines():
        if line.startswith("REGISTERED_MODEL="):
            return line.split("=", 1)[1]
    raise SystemExit("REGISTERED_MODEL missing in versions.env")


def get_model(client, name):
    try:
        return client.get_registered_model(name)
    except MlflowException as e:
        if e.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_row(run, **extra):
    return {**extra, "run_id": run.info.run_id, "run_name": run.info.run_name, "status": run.info.status,
            "start_time": run.info.start_time, "end_time": run.info.end_time,
            **{f"params.{k}": v for k, v in run.data.params.items()},
            **{f"metrics.{k}": v for k, v in run.data.metrics.items()},
            **{f"tags.{k}": v for k, v in run.data.tags.items() if not k.startswith("mlflow.")}}


def archive(client, s3, name, model, out):
    out.mkdir(parents=True, exist_ok=True)
    aliases = {v: [a for a, av in model.aliases.items() if av == v] for v in model.aliases.values()} if model else {}
    versions = sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)) if model else []
    (out / "versions.json").write_text(json.dumps({"name": name, "aliases": dict(model.aliases) if model else {},
        "versions": [{"version": v.version, "run_id": v.run_id, "source": v.source, "created": v.creation_timestamp,
                      "aliases": aliases.get(v.version, []), "tags": v.tags} for v in versions]}, indent=1))
    runs = [run_row(client.get_run(v.run_id), version=v.version) for v in versions if v.run_id]
    write_csv(out / "training_runs.csv", runs)
    run_ids = {v.run_id for v in versions}
    exp = client.get_experiment_by_name(DECISIONS_EXPERIMENT)
    decisions = []
    if exp and run_ids:
        found = client.search_runs([exp.experiment_id], max_results=5000, order_by=["attributes.start_time ASC"])
        decisions = [run_row(r) for r in found if r.data.tags.get("candidate_run_id") in run_ids]
    write_csv(out / "decisions.csv", decisions)
    try:
        s3.download_file(STATE_BUCKET, f"{name}/monitor_state.json", str(out / "monitor_state.json"))
    except s3.exceptions.ClientError:
        pass
    print(f"archived {name}: {len(versions)} versions, {len(runs)} training runs, {len(decisions)} decisions -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", help="directory for the archived lineage (versions, runs, decisions, monitor state)")
    ap.add_argument("--name", help="new name of the registered model; with --archive (default <name>-archived-<ts>)")
    ap.add_argument("--s3-endpoint", default=os.getenv("S3_ENDPOINT", "http://localhost:9000"))
    ap.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    a = ap.parse_args()
    name = registered_model()
    client = MlflowClient(a.tracking_uri)
    s3 = boto3.client("s3", endpoint_url=a.s3_endpoint, region_name="us-east-1")

    subprocess.run(["kubectl", "exec", "-n", "pipeline", "rabbitmq-server-0", "-c", "rabbitmq", "--",
                    "rabbitmqctl", "purge_queue", "eurosat-retrain"], check=True, capture_output=True)

    model = get_model(client, name)
    if a.archive:
        archive(client, s3, name, model, Path(a.archive))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if model and client.search_model_versions(f"name='{name}'", max_results=1):
        new = (a.name or f"{name}-archived-{stamp}") if a.archive else f"{name}-discarded-{stamp}"
        client.rename_registered_model(name, new)
        print(f"registered model {name} -> {new}")
    elif model:  # created but never got a version (a Job failed between create and register)
        client.delete_registered_model(name)

    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=STATE_BUCKET, Prefix=f"{name}/"):
        keys += [o["Key"] for o in page.get("Contents", [])]
    for key in keys:  # not delete_objects: MinIO 2024-12 wants Content-MD5, boto3 >= 1.36 sends CRC32 instead
        s3.delete_object(Bucket=STATE_BUCKET, Key=key)
    print(f"reset {name}: {len(keys)} monitor objects removed, queue purged")


if __name__ == "__main__":
    main()
