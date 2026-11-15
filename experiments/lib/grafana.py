#!/usr/bin/env python3
"""Grafana API helpers (plan-campaign CP9): service-account token, annotations, panel rendering.

  python experiments/lib/grafana.py token      create the service account + token once -> secrets/grafana-token

Needs the Grafana port-forward from scripts/dev-env.sh (localhost:3000). annotate() is best-effort: a
measurement never fails because Grafana is down. render() needs the image renderer scaled to 1 (capture.py).
"""
import base64
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GRAFANA = os.getenv("GRAFANA_URL", "http://localhost:3000")
TOKEN_FILE = ROOT / "secrets/grafana-token"
SA_NAME = "thesis-capture"
DASHBOARDS = {"thesis-serving": "serving", "eurosat-pipeline": "pipeline", "thesis-resources": "resources",
              "thesis-ctcd": "ctcd"}
TZ = "Europe/Warsaw"


def _admin_auth():
    def secret(key):
        out = subprocess.run(["kubectl", "-n", "monitoring", "get", "secret", "monitoring-grafana", "-o",
                              f"jsonpath={{.data.{key}}}"], capture_output=True, text=True, check=True).stdout
        return base64.b64decode(out).decode()
    return "Basic " + base64.b64encode(f"{secret('admin-user')}:{secret('admin-password')}".encode()).decode()


def _call(method, path, auth, payload=None, timeout=30, raw=False):
    req = urllib.request.Request(GRAFANA + path, method=method,
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Authorization": auth, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
    return body if raw else json.loads(body or b"null")


def create_token():
    """Idempotent: reuses the service account, adds a new token (the old one stays valid)."""
    auth = _admin_auth()
    found = _call("GET", f"/api/serviceaccounts/search?query={SA_NAME}", auth)["serviceAccounts"]
    sa = found[0] if found else _call("POST", "/api/serviceaccounts", auth, {"name": SA_NAME, "role": "Editor"})
    token = _call("POST", f"/api/serviceaccounts/{sa['id']}/tokens", auth, {"name": f"capture-{int(time.time())}"})
    TOKEN_FILE.parent.mkdir(exist_ok=True)
    TOKEN_FILE.write_text(token["key"])
    TOKEN_FILE.chmod(0o600)
    print(f"token written to {TOKEN_FILE}")


def _token_auth():
    return "Bearer " + TOKEN_FILE.read_text().strip()


def annotate(text, tags, t_ms=None, t_end_ms=None):
    """Point (or region with t_end_ms) annotation on every dashboard. Returns its id or None."""
    payload = {"time": int(t_ms if t_ms is not None else time.time() * 1000), "tags": [str(t) for t in tags if t],
               "text": text}
    if t_end_ms is not None:
        payload["timeEnd"] = int(t_end_ms)
    try:
        return _call("POST", "/api/annotations", _token_auth(), payload, timeout=5).get("id")
    except Exception as e:  # noqa: BLE001 - best-effort by design
        print(f"grafana annotation skipped: {e!r}", flush=True)
        return None


def links(t_from, t_to):
    """Dashboard URLs for a time range (epoch seconds), for run.json."""
    q = urllib.parse.urlencode({"from": int(t_from * 1000), "to": int(t_to * 1000), "orgId": 1})
    return {name: f"{GRAFANA}/d/{uid}/_?{q}" for uid, name in DASHBOARDS.items()}


def render(uid, panel_id, t_from_ms, t_to_ms, path, width=1800, height=600, timeout=120):
    q = urllib.parse.urlencode({"orgId": 1, "panelId": panel_id, "from": int(t_from_ms), "to": int(t_to_ms),
                                "width": width, "height": height, "theme": "light", "tz": TZ})
    png = _call("GET", f"/render/d-solo/{uid}/_?{q}", _token_auth(), timeout=timeout, raw=True)
    Path(path).write_bytes(png)
    return path


if __name__ == "__main__":
    if sys.argv[1:] == ["token"]:
        create_token()
    else:
        print(__doc__)
        sys.exit(2)
