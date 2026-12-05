#!/usr/bin/env python3
"""Reserved vs used CPU/memory-seconds per pod over a run -> <run>/resources.csv.
Needs the Prometheus port-forward from scripts/dev-env.sh. Pods are matched by name, so the numbers
cover the eurosat-* training and predictor pods."""
import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

STEP_SECONDS = 10  # PROM_SCRAPE_INTERVAL
QUERIES = Path(__file__).resolve().parent / "queries"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--prometheus", default="http://localhost:9090")
    a = ap.parse_args()
    t_start = json.loads((a.run / "run.json").read_text())["t_start"]
    t_end = time.time()
    span = f"{int(t_end - t_start) + STEP_SECONDS}s"
    with open(a.run / "resources.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "namespace", "pod", "value"])
        for path in sorted(QUERIES.glob("*.promql")):
            query = (path.read_text().strip().replace("RANGE", span).replace("STEP_SECONDS", str(STEP_SECONDS))
                     .replace("STEP", f"{STEP_SECONDS}s"))
            url = f"{a.prometheus}/api/v1/query?" + urllib.parse.urlencode({"query": query, "time": t_end})
            for r in json.load(urllib.request.urlopen(url, timeout=60))["data"]["result"]:
                writer.writerow([path.stem, r["metric"].get("namespace"), r["metric"].get("pod"), r["value"][1]])
    print(a.run / "resources.csv")


if __name__ == "__main__":
    main()
