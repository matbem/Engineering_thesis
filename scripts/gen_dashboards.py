"""Generator of the campaign dashboards (plan-campaign CP8): serving, resources, CT/CD ConfigMaps.

  python scripts/gen_dashboards.py manifests/platform/monitoring

Edit here, regenerate, then kubectl apply -f the YAMLs. Panel ids are fixed: experiments/lib/capture.yaml renders by id.
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
DS = {"type": "prometheus", "uid": "${datasource}"}
EXPERIMENT_ANNOTATION = {
    "name": "Experiments", "enable": True, "iconColor": "purple",
    "datasource": {"type": "grafana", "uid": "-- Grafana --"},
    "target": {"type": "tags", "tags": ["experiment"], "matchAny": True, "limit": 500}}
CPU_LIMIT_ANNOTATION = {
    "name": "Trainer CPU limit change", "enable": True, "iconColor": "orange", "datasource": DS,
    "expr": 'changes(kube_pod_container_resource_limits{namespace="pipeline",container="train",resource="cpu"}[20s]) > 0',
    "step": "10s", "titleFormat": "CPU limit changed", "textFormat": "{{pod}}", "useValueForTime": False}
PRED = 'namespace="models",pod=~"eurosat-predictor-.*"'
TRAIN = 'namespace="pipeline",pod=~"eurosat-train-.*"'
LIVE = ('* on (namespace, pod) group_left () max by (namespace, pod) '
        '(kube_pod_status_phase{namespace=~"models|pipeline",phase=~"Pending|Running"})')


def target(ref, expr, legend="", instant=False, fmt=None):
    t = {"refId": ref, "expr": expr, "legendFormat": legend, "datasource": DS}
    if instant:
        t.update(instant=True, range=False)
    if fmt:
        t["format"] = fmt
    return t


def panel(pid, kind, title, grid, targets, description="", unit=None, stack=False, extra=None, decimals=None):
    defaults = {}
    if unit:
        defaults["unit"] = unit
    if decimals is not None:
        defaults["decimals"] = decimals
    if kind == "timeseries":
        defaults["custom"] = {"stacking": {"mode": "normal" if stack else "none"}, "fillOpacity": 30 if stack else 0,
                              "lineWidth": 1, "showPoints": "never"}
    p = {"id": pid, "type": kind, "title": title, "description": description, "gridPos": dict(zip("xywh", grid)),
         "datasource": DS, "targets": targets, "fieldConfig": {"defaults": defaults, "overrides": []}}
    if kind == "timeseries":
        p["options"] = {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                        "tooltip": {"mode": "multi", "sort": "none"}}
    p.update(extra or {})
    return p


def row(pid, title, y):
    return {"id": pid, "type": "row", "title": title, "gridPos": {"x": 0, "y": y, "w": 24, "h": 1},
            "collapsed": False, "panels": []}


def dashboard(uid, title, panels, tags, annotations=(EXPERIMENT_ANNOTATION,)):
    return {"uid": uid, "title": title, "tags": ["thesis", *tags], "schemaVersion": 39, "editable": True,
            "time": {"from": "now-3h", "to": "now"}, "refresh": "10s", "timezone": "Europe/Warsaw",
            "templating": {"list": [{"name": "datasource", "type": "datasource", "query": "prometheus",
                                     "label": "Data source"}]},
            "annotations": {"list": [{"builtIn": 1, "datasource": {"type": "grafana", "uid": "-- Grafana --"},
                                      "enable": True, "hide": True, "iconColor": "rgba(0, 211, 255, 1)",
                                      "name": "Annotations & Alerts", "type": "dashboard"}, *annotations]},
            "panels": panels}


def table_merge(rename):
    return {"transformations": [
        {"id": "merge", "options": {}},
        {"id": "organize", "options": {"excludeByName": {"Time": True}, "renameByName": rename}}]}


def configmap(name, key, comment, dash):
    body = json.dumps(dash, indent=2)
    return (f"# {comment}\n# Generated for plan-campaign CP8: fixed uid and panel ids (experiments/lib/capture.yaml renders by id).\n"
            "apiVersion: v1\nkind: ConfigMap\nmetadata:\n"
            f"  name: {name}\n  namespace: monitoring\n  labels:\n    grafana_dashboard: \"1\"\ndata:\n  {key}: |\n"
            + "\n".join("    " + line for line in body.splitlines()) + "\n")


# --- serving -------------------------------------------------------------------------------------------
QP = f'kn_serving_invocation_duration_seconds_bucket{{{PRED}}}'
ACT = 'http_server_request_duration_seconds_bucket{job="activator-service",kn_service_name="eurosat-predictor"}'
serving = dashboard("thesis-serving", "Thesis: serving (Knative / KServe eurosat)", [
    panel(1, "timeseries", "Predictor pods by phase", (0, 0, 12, 8), [
        target("A", f'sum by (phase) (kube_pod_status_phase{{{PRED}}} == 1)', "{{phase}}"),
        target("B", f'sum(kube_pod_status_ready{{{PRED},condition="true"}}) or vector(0)', "Ready"),
        target("C", f'count(kube_pod_deletion_timestamp{{{PRED}}}) or vector(0)', "Terminating (not serving)")],
        "Stacked: pod phase (kube-state-metrics). Lines: Ready, and pods with a deletionTimestamp, which no longer "
        "receive requests although they stay Running for ~30 s of drain (docs/spikes.md CP0.2).",
        decimals=0, stack=True, extra={"fieldConfig": {"defaults": {"decimals": 0, "custom": {
            "stacking": {"mode": "normal"}, "fillOpacity": 30, "lineWidth": 1, "showPoints": "never"}},
            "overrides": [{"matcher": {"id": "byRegexp", "options": "Ready|Terminating.*"}, "properties": [
                {"id": "custom.stacking", "value": {"mode": "none"}}, {"id": "custom.fillOpacity", "value": 0},
                {"id": "custom.lineWidth", "value": 2}]}]}}),
    panel(2, "timeseries", "Autoscaler: desired vs actual pods, panic mode", (12, 0, 12, 8), [
        target("A", 'sum(kn_revision_pods_desired{kn_service_name="eurosat-predictor"})', "desired"),
        target("B", 'sum(kn_revision_pods_requested{kn_service_name="eurosat-predictor"})', "requested"),
        target("C", 'sum(kn_revision_pods_count{kn_service_name="eurosat-predictor"})', "actual (ready)"),
        target("D", 'max(kn_revision_panic_mode{kn_service_name="eurosat-predictor"})', "panic mode")],
        "Knative KPA metrics, summed over revisions of eurosat-predictor.", decimals=0),
    panel(3, "timeseries", "Request rate", (0, 8, 12, 8), [
        target("A", 'sum(rate(http_server_request_duration_seconds_count{job="activator-service",'
                    'kn_service_name="eurosat-predictor"}[$__rate_interval]))', "activator"),
        target("B", f'sum(rate(kn_serving_invocation_duration_seconds_count{{{PRED}}}[$__rate_interval]))',
               "queue-proxy (all pods)")],
        "With target-burst-capacity -1 every request passes the activator, so both lines should agree.", unit="reqps"),
    panel(4, "timeseries", "Server-side latency (queue-proxy) p50 / p95", (12, 8, 12, 8), [
        target("A", f'histogram_quantile(0.5, sum by (le) (rate({QP}[$__rate_interval])))', "p50"),
        target("B", f'histogram_quantile(0.95, sum by (le) (rate({QP}[$__rate_interval])))', "p95")],
        "Histogram buckets end at 10 s: values above are reported as 10 s. Client-side latency is in samples.csv.",
        unit="s"),
    panel(5, "timeseries", "Activator latency p95 (includes cold-start buffering)", (0, 16, 12, 8), [
        target("A", f'histogram_quantile(0.95, sum by (le) (rate({ACT}[$__rate_interval])))', "p95"),
        target("B", f'histogram_quantile(0.5, sum by (le) (rate({ACT}[$__rate_interval])))', "p50")],
        "Buckets end at 10 s.", unit="s"),
    panel(6, "table", "Cold start per pod (kube-state-metrics, 1 s resolution)", (12, 16, 12, 8), [
        target("A", f'max by (pod) (max_over_time(kube_pod_status_scheduled_time{{{PRED}}}[$__range])) - '
                    f'max by (pod) (max_over_time(kube_pod_created{{{PRED}}}[$__range]))', instant=True, fmt="table"),
        target("B", f'max by (pod) (max_over_time(kube_pod_start_time{{{PRED}}}[$__range])) - '
                    f'max by (pod) (max_over_time(kube_pod_status_scheduled_time{{{PRED}}}[$__range]))',
               instant=True, fmt="table"),
        target("C", f'max by (pod) (max_over_time(kube_pod_status_ready_time{{{PRED}}}[$__range])) - '
                    f'max by (pod) (max_over_time(kube_pod_start_time{{{PRED}}}[$__range]))', instant=True, fmt="table")],
        "Per pod in the time range. The ms breakdown is in phases.csv (podwatch).", unit="s",
        extra=table_merge({"Value #A": "created → scheduled", "Value #B": "scheduled → started",
                           "Value #C": "started → Ready"})),
], ["knative", "kserve"])

# --- resources -------------------------------------------------------------------------------------------
RES_REQ = (f'sum by (namespace) (kube_pod_container_resource_requests{{namespace=~"models|pipeline",'
           f'pod=~"eurosat-.*",resource="cpu"}} {LIVE})')
RES_USED = ('sum by (namespace) (rate(container_cpu_usage_seconds_total{namespace=~"models|pipeline",'
            'pod=~"eurosat-.*",container=""}[1m]))')
resources = dashboard("thesis-resources", "Thesis: reserved vs used resources", [
    panel(1, "timeseries", "CPU: reserved (requests) vs used, per namespace", (0, 0, 24, 9), [
        target("A", RES_REQ, "reserved {{namespace}}"),
        target("B", RES_USED, "used {{namespace}}")],
        "Reserved = CPU requests of Pending/Running eurosat pods (Completed Job pods excluded). Used = cAdvisor, "
        "pod-level cgroup (container=\"\").", unit="cores"),
    panel(2, "stat", "Reserved core·s in range", (0, 9, 8, 6), [
        target("A", f'sum_over_time({RES_REQ}[$__range:10s]) * 10', "{{namespace}}", instant=True)],
        "Step function integral, 10 s step.", unit="none", decimals=0,
        extra={"options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "textMode": "value_and_name",
                           "colorMode": "none", "graphMode": "none"}}),
    panel(3, "stat", "Used core·s in range", (8, 9, 8, 6), [
        target("A", f'sum_over_time({RES_USED}[$__range:10s]) * 10', "{{namespace}}", instant=True)],
        "", unit="none", decimals=0,
        extra={"options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "textMode": "value_and_name",
                           "colorMode": "none", "graphMode": "none"}}),
    panel(4, "gauge", "Utilisation: used / reserved in range", (16, 9, 8, 6), [
        target("A", f'sum_over_time({RES_USED}[$__range:10s]) / sum_over_time({RES_REQ}[$__range:10s])',
               "{{namespace}}", instant=True)],
        "", unit="percentunit", decimals=0,
        extra={"options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "showThresholdMarkers": False}}),
    panel(5, "timeseries", "Memory: reserved vs working set, per namespace", (0, 15, 24, 8), [
        target("A", f'sum by (namespace) (kube_pod_container_resource_requests{{namespace=~"models|pipeline",'
                    f'pod=~"eurosat-.*",resource="memory"}} {LIVE})', "reserved {{namespace}}"),
        target("B", 'sum by (namespace) (container_memory_working_set_bytes{namespace=~"models|pipeline",'
                    'pod=~"eurosat-.*",container=""})', "working set {{namespace}}")], unit="bytes"),
], ["resources"], annotations=(EXPERIMENT_ANNOTATION, CPU_LIMIT_ANNOTATION))

# --- CT/CD ------------------------------------------------------------------------------------------------
BAR = {"options": {"xField": "block", "orientation": "vertical", "showValue": "never", "stacking": "none",
                   "groupWidth": 0.7, "barWidth": 0.9, "legend": {"showLegend": True, "placement": "bottom",
                                                                   "displayMode": "list"}}}
ctcd = dashboard("thesis-ctcd", "Thesis: CT/CD loop per block", [
    panel(1, "barchart", "Live accuracy per block: champion vs candidate", (0, 0, 24, 8), [
        target("A", 'max by (block) (last_over_time(live_accuracy{role="champion"}[$__range]))', "champion",
               instant=True, fmt="table"),
        target("B", 'max by (block) (last_over_time(live_accuracy{role="candidate"}[$__range]))', "candidate",
               instant=True, fmt="table")], unit="percentunit",
        extra={**table_merge({"Value #A": "champion", "Value #B": "candidate"}), **BAR,
               "fieldConfig": {"defaults": {"unit": "percentunit", "min": 0.5, "max": 1}, "overrides": []}}),
    panel(2, "barchart", "Mean confidence (max softmax) per block", (0, 8, 12, 8), [
        target("A", 'max by (block) (last_over_time(live_mean_confidence{role="champion"}[$__range]))', "champion",
               instant=True, fmt="table"),
        target("B", 'max by (block) (last_over_time(live_mean_confidence{role="candidate"}[$__range]))',
               "candidate", instant=True, fmt="table")],
        "Label-free drift signal; never a decision input.",
        extra={**table_merge({"Value #A": "champion", "Value #B": "candidate"}), **BAR,
               "fieldConfig": {"defaults": {"unit": "percentunit", "min": 0.5, "max": 1}, "overrides": []}}),
    panel(3, "barchart", "Drift strength t per block", (12, 8, 12, 8), [
        target("A", 'max by (block, kind) (last_over_time(drift_t[$__range]))', "{{kind}}", instant=True,
               fmt="table")],
        "From data/eurosat/manifest.json via the driver. Stacked kinds = a drift on top of an earlier one.",
        extra={"transformations": [{"id": "groupingToMatrix", "options": {
            "columnField": "kind", "rowField": "block", "valueField": "Value"}}],
            "options": {**BAR["options"], "xField": "block\\kind", "stacking": "normal"},
            "fieldConfig": {"defaults": {"unit": "none", "min": 0}, "overrides": []}}),
    panel(4, "table", "Decisions per block", (0, 16, 24, 9), [
        target("A", 'max by (block) (last_over_time(decision[$__range]))', instant=True, fmt="table"),
        target("B", 'max by (block) (last_over_time(retrain_requested[$__range]))', instant=True, fmt="table"),
        target("C", 'max by (block) (last_over_time(mcnemar_p[$__range]))', instant=True, fmt="table"),
        target("D", 'max by (block) (last_over_time(mcnemar_b[$__range]))', instant=True, fmt="table"),
        target("E", 'max by (block) (last_over_time(mcnemar_c[$__range]))', instant=True, fmt="table")],
        "decision: 1 promoted, 0 rolled back, empty = no candidate evaluated on this block.",
        extra=table_merge({"Value #A": "decision", "Value #B": "retrain requested", "Value #C": "McNemar p",
                           "Value #D": "b (cand. right)", "Value #E": "c (champ. right)"})),
], ["ctcd"])

for name, key, comment, dash, fname in (
        ("thesis-serving-dashboard", "thesis-serving.json",
         "Grafana dashboard \"Thesis: serving\": Knative/KServe scaling of the eurosat predictor (E1, E3).",
         serving, "serving-dashboard.yaml"),
        ("thesis-resources-dashboard", "thesis-resources.json",
         "Grafana dashboard \"Thesis: reserved vs used resources\" (E3, E5, E8).", resources,
         "resources-dashboard.yaml"),
        ("thesis-ctcd-dashboard", "thesis-ctcd.json",
         "Grafana dashboard \"Thesis: CT/CD loop per block\": live accuracy, drift, decisions (E5).", ctcd,
         "ctcd-dashboard.yaml")):
    (OUT / fname).write_text(configmap(name, key, comment, dash))
    print(OUT / fname)
