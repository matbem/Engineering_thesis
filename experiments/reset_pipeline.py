#!/usr/bin/env python3
"""Start a lineage from scratch: empties the retrain queue, drops the monitor and lineage state.

Candidates stay in MinIO (immutable), and history.jsonl + monitor_state.json are first saved to
--archive. The next block sent by the driver bootstraps a new champion on the existing ISVC.
"""
import argparse
import os
import subprocess
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parent.parent
BUCKET = "models"


def model_prefix():
    for line in (ROOT / "versions.env").read_text().splitlines():
        if line.startswith("MODEL_PREFIX="):
            return line.split("=", 1)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", help="directory for the old state; default experiments/results/<run>/lineage")
    ap.add_argument("--s3-endpoint", default=os.getenv("S3_ENDPOINT", "http://localhost:9000"))
    a = ap.parse_args()
    prefix = model_prefix()
    s3 = boto3.client("s3", endpoint_url=a.s3_endpoint, region_name="us-east-1")

    if a.archive:
        Path(a.archive).mkdir(parents=True, exist_ok=True)
        for name in ("history.jsonl", "monitor_state.json", "champion.json"):
            try:
                s3.download_file(BUCKET, f"{prefix}/{name}", str(Path(a.archive) / name))
            except s3.exceptions.ClientError:
                pass

    subprocess.run(["kubectl", "exec", "-n", "pipeline", "rabbitmq-server-0", "-c", "rabbitmq", "--",
                    "rabbitmqctl", "purge_queue", "eurosat-retrain"], check=True, capture_output=True)
    keys = [f"{prefix}/{n}" for n in ("champion.json", "candidate.json", "history.jsonl", "monitor_state.json")]
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{prefix}/monitor/"):
        keys += [o["Key"] for o in page.get("Contents", [])]
    for key in keys:
        s3.delete_object(Bucket=BUCKET, Key=key)
    print(f"reset {prefix}: {len(keys)} objects removed, queue purged")


if __name__ == "__main__":
    main()
