#!/usr/bin/env python3
"""Captures the Grafana panels of a finished run (plan-campaign CP9.5) and optionally a TSDB snapshot.

  experiments/lib/capture.py --run-dir experiments/x3b/results/x3b-...      PNG + CSV of every panel listed for the run's experiment
  capture.py --snapshot                                  Prometheus TSDB snapshot + MLflow DB -> experiments/snapshots/<date>/
                                                         (gitignored; ~1.3 GB, copied from the PVC on the node)
  capture.py --check --from-s 3600                       run every panel query once, report errors / no data

PNGs come from the Grafana Image Renderer, which is scaled to 1 only for the capture (it is kept at 0 while
measuring). CSVs: each panel's PromQL, read from the dashboard ConfigMap in this repo, with Grafana's variables
substituted, fetched through the Prometheus HTTP API (query_range at 10 s, or one instant query for table/stat
panels). Long format: panel, ref, series (labels), t, value. Needs the port-forwards of scripts/dev-env.sh.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import grafana  # noqa: E402

PROMETHEUS = "http://localhost:9090"
STEP_S = 10  # PROM_SCRAPE_INTERVAL
RATE_INTERVAL = "40s"  # Grafana's $__rate_interval at a 10 s scrape: max(interval + scrape, 4 x scrape)
RENDERER = ("monitoring", "monitoring-grafana-image-renderer")
PROM_POD = ("monitoring", "prometheus-monitoring-kube-prometheus-prometheus-0", "prometheus")
NODE = "thesis"  # minikube node container (MINIKUBE_PROFILE, docker driver)
CONFIG = yaml.safe_load((Path(__file__).resolve().parent / "capture.yaml").read_text())


def flatten(items):
    for item in items:
        if isinstance(item, list):
            yield from flatten(item)
        else:
            yield item


def panels_for(experiment):
    return [{**CONFIG["defaults"], **p} for p in flatten(CONFIG["experiments"].get(experiment, []))]


def dashboard(uid):
    src = CONFIG["dashboards"][uid]
    return json.loads(yaml.safe_load((ROOT / src["file"]).read_text())["data"][src["key"]])


def panel_targets(uid, panel_id):
    found = [p for p in dashboard(uid)["panels"] if p.get("id") == panel_id]
    if not found:
        raise SystemExit(f"{uid}: no panel id {panel_id}")
    p = found[0]
    return p, [t for t in p.get("targets", []) if t.get("expr")]


def substitute(expr, range_s):
    return (expr.replace("$__range", f"{int(range_s)}s").replace("$__rate_interval", RATE_INTERVAL)
            .replace("$__interval", f"{STEP_S}s"))


def prom(path, **params):
    url = f"{PROMETHEUS}/api/v1/{path}?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as resp:
        body = json.load(resp)
    if body["status"] != "success":
        raise RuntimeError(body)
    return body["data"]["result"]


def fetch(target, t_from, t_to):
    """[(series labels, [(t, value)])]. Instant targets (tables, stats) are evaluated once at t_to."""
    expr = substitute(target["expr"], t_to - t_from)
    if target.get("instant"):
        return [(r["metric"], [r["value"]]) for r in prom("query", query=expr, time=t_to)]
    return [(r["metric"], r["values"]) for r in prom("query_range", query=expr, start=t_from, end=t_to, step=STEP_S)]


def write_csv(path, panel_id, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["panel_id", "ref", "legend", "series", "t", "value"])
        for ref, legend, labels, values in rows:
            for t, v in values:
                writer.writerow([panel_id, ref, legend, json.dumps(labels, sort_keys=True), t, v])


def kubectl(*args, **kw):
    return subprocess.run(["kubectl", *args], check=True, capture_output=True, text=True, **kw).stdout


def renderer(replicas):
    kubectl("-n", RENDERER[0], "scale", "deploy", RENDERER[1], f"--replicas={replicas}")
    if replicas:
        kubectl("-n", RENDERER[0], "rollout", "status", "deploy", RENDERER[1], "--timeout=180s")
        time.sleep(3)


def run_window(run_dir, margin_s):
    meta = json.loads((run_dir / "run.json").read_text())
    t_end = meta.get("t_end") or (run_dir / "run.json").stat().st_mtime
    experiment = meta.get("experiment") or run_dir.name.split("-")[0]
    return experiment, meta["t_start"] - margin_s, t_end + margin_s


def capture(run_dir, margin_s, render=True):
    experiment, t_from, t_to = run_window(run_dir, margin_s)
    panels = panels_for(experiment)
    if not panels:
        print(f"{run_dir.name}: nothing configured for experiment {experiment!r} in capture.yaml")
        return 0
    out = run_dir / "grafana"
    out.mkdir(exist_ok=True)
    failures = 0
    for p in panels:
        _, targets = panel_targets(p["uid"], p["panel_id"])
        rows = []
        for t in targets:
            for labels, values in fetch(t, t_from, t_to):
                rows.append((t["refId"], t.get("legendFormat", ""), labels, values))
        write_csv(out / f"{p['name']}.csv", p["panel_id"], rows)
        if render:
            try:
                grafana.render(p["uid"], p["panel_id"], t_from * 1000, t_to * 1000, out / f"{p['name']}.png",
                               p["width"], p["height"])
            except Exception as e:  # noqa: BLE001 - one failed panel must not lose the others
                failures += 1
                print(f"  render failed {p['name']}: {e!r}", flush=True)
        print(f"  {p['name']}: {len(rows)} series", flush=True)
    (out / "window.json").write_text(json.dumps({"experiment": experiment, "from": t_from, "to": t_to,
                                                 "step_s": STEP_S, "rate_interval": RATE_INTERVAL}, indent=2))
    return failures


def prometheus_host_path():
    """The Prometheus image is distroless (no sh/tar), so kubectl cp cannot work: read the PVC's hostPath
    directly from the minikube node container (docker driver)."""
    ns, pod, _ = PROM_POD
    pvc = kubectl("-n", ns, "get", "pod", pod, "-o",
                  "jsonpath={.spec.volumes[?(@.persistentVolumeClaim)].persistentVolumeClaim.claimName}")
    pv = kubectl("-n", ns, "get", "pvc", pvc, "-o", "jsonpath={.spec.volumeName}")
    return kubectl("get", "pv", pv, "-o", "jsonpath={.spec.hostPath.path}") + "/prometheus-db"


def mlflow_backup(dest):
    """Online SQLite backup of the MLflow backend store (runs, registered models, aliases, decision log).
    minikube delete destroys the PVC, so this copy is the only one (docs/spikes.md ML0.7)."""
    kubectl("-n", "pipeline", "exec", "deploy/mlflow", "-c", "mlflow", "--", "python", "-c",
            "import sqlite3; s=sqlite3.connect('/data/mlflow.db'); d=sqlite3.connect('/tmp/backup.db'); s.backup(d); d.close()")
    with open(dest, "wb") as f:
        subprocess.run(["kubectl", "-n", "pipeline", "exec", "deploy/mlflow", "-c", "mlflow", "--", "cat", "/tmp/backup.db"],
                       stdout=f, check=True)
    kubectl("-n", "pipeline", "exec", "deploy/mlflow", "-c", "mlflow", "--", "rm", "-f", "/tmp/backup.db")
    print(f"mlflow: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def snapshot():
    name = json.load(urllib.request.urlopen(urllib.request.Request(
        f"{PROMETHEUS}/api/v1/admin/tsdb/snapshot", method="POST"), timeout=300))["data"]["name"]
    dest = ROOT / "experiments/snapshots" / time.strftime("%Y%m%d")
    dest.mkdir(parents=True, exist_ok=True)
    src = f"{prometheus_host_path()}/snapshots"
    tar = subprocess.Popen(["docker", "exec", NODE, "tar", "-C", src, "-c", name], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(dest)], stdin=tar.stdout, check=True)
    if tar.wait() != 0:
        raise SystemExit("copying the snapshot out of the node failed")
    subprocess.run(["docker", "exec", NODE, "rm", "-rf", f"{src}/{name}"], check=True)
    size = sum(f.stat().st_size for f in (dest / name).rglob("*") if f.is_file()) / 1e6
    print(f"snapshot: {dest / name} ({size:.0f} MB)")
    mlflow_backup(dest / f"{name}-mlflow.db")
    print(f"  check: docker run --rm --user $(id -u) -p 9091:9090 -v {dest / name}:/prometheus quay.io/prometheus/prometheus:v3.14.0-distroless "
          "--storage.tsdb.path=/prometheus --config.file=/etc/prometheus/prometheus.yml")


def check(from_s):
    """Every panel query of every dashboard, once over the last from_s seconds."""
    t_to = time.time()
    bad = 0
    for uid in CONFIG["dashboards"]:
        for p in dashboard(uid)["panels"]:
            for t in p.get("targets", []):
                if not t.get("expr"):
                    continue
                try:
                    n = len(fetch(t, t_to - from_s, t_to))
                    status = "ok" if n else "NO DATA"
                except Exception as e:  # noqa: BLE001
                    n, status = 0, f"ERROR {e}"
                    bad += 1
                if status != "ok":
                    print(f"{uid:17} {p['id']:>3} {t['refId']} {status:8} {p['title'][:60]}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, action="append", default=[])
    ap.add_argument("--margin-s", type=float, default=60, help="added before t_start and after t_end")
    ap.add_argument("--no-render", action="store_true", help="CSV only (renderer not needed)")
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--from-s", type=float, default=3600)
    a = ap.parse_args()
    failures = 0
    if a.check:
        failures += check(a.from_s)
    if a.run_dir:
        render = not a.no_render
        if render:
            renderer(1)
        try:
            for d in a.run_dir:
                print(d.name, flush=True)
                failures += capture(d.resolve(), a.margin_s, render)
        finally:
            if render:
                renderer(0)
    if a.snapshot:
        snapshot()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
