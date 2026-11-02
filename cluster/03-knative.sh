#!/usr/bin/env bash
# Knative Serving + Kourier. Supplies the scale-to-zero data plane that KServe
# drives in Knative deployment mode.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

banner "03 - Knative Serving ${KNATIVE_VERSION} + Kourier ${KOURIER_VERSION}"
require_cluster

SERVING="https://github.com/knative/serving/releases/download/${KNATIVE_VERSION}"
KOURIER="https://github.com/knative-extensions/net-kourier/releases/download/${KOURIER_VERSION}"

# CRDs first, separately - core contains resources of these types.
k apply -f "${SERVING}/serving-crds.yaml"
k wait --for=condition=Established crd --all --timeout=120s

k apply -f "${SERVING}/serving-core.yaml"
wait_deploys_available knative-serving 300s

k apply -f "${KOURIER}/kourier.yaml"
wait_deploys_available kourier-system 300s

# --- networking -------------------------------------------------------------
# Without this no ingress is ever programmed and every Route stays unready.
k patch configmap/config-network -n knative-serving --type merge \
  -p '{"data":{"ingress-class":"kourier.ingress.networking.knative.dev"}}'

# Local-only: NodePort instead of LoadBalancer (no cloud-controller on minikube).
# Phase 3: revert to LoadBalancer and point config-domain at the cloud LB IP.
k patch svc kourier -n kourier-system -p '{"spec":{"type":"NodePort"}}'
IP="$(minikube ip -p "${MINIKUBE_PROFILE}")"
k patch configmap/config-domain -n knative-serving --type merge \
  -p "{\"data\":{\"${IP}.sslip.io\":\"\"}}"

# --- thesis parameters ------------------------------------------------------
# Set explicitly rather than inherited, so the values behind the scale-down
# measurements are recorded in versions.env instead of in a cluster's state.
k patch configmap/config-autoscaler -n knative-serving --type merge -p "$(cat <<JSON
{"data":{
  "enable-scale-to-zero":"${KN_ENABLE_SCALE_TO_ZERO}",
  "scale-to-zero-grace-period":"${KN_SCALE_TO_ZERO_GRACE_PERIOD}",
  "scale-to-zero-pod-retention-period":"${KN_SCALE_TO_ZERO_POD_RETENTION_PERIOD}",
  "stable-window":"${KN_STABLE_WINDOW}"
}}
JSON
)"

# --- metrics ----------------------------------------------------------------
# Knative >= 1.20 exports through OpenTelemetry and both protocols default to
# "none": unset, the control plane never opens :9090 and the queue-proxy never
# opens :9091, so every ServiceMonitor/PodMonitor target below returns 503.
k patch configmap/config-observability -n knative-serving --type merge -p "$(cat <<JSON
{"data":{
  "metrics-protocol":"${KN_METRICS_PROTOCOL}",
  "metrics-export-interval":"${KN_METRICS_EXPORT_INTERVAL}",
  "request-metrics-protocol":"${KN_REQUEST_METRICS_PROTOCOL}",
  "request-metrics-export-interval":"${KN_METRICS_EXPORT_INTERVAL}"
}}
JSON
)"

# Restart so the new observability config is picked up (it is read at startup).
k rollout restart deploy -n knative-serving
wait_deploys_rolled knative-serving 300s

# Scrape targets. Needs the CRDs from 02-monitoring.sh.
k apply -f "${MANIFESTS_DIR}/platform/monitoring/"

# --- report -----------------------------------------------------------------
echo "--- autoscaler settings (thesis parameters) ---"
for key in enable-scale-to-zero scale-to-zero-grace-period scale-to-zero-pod-retention-period stable-window; do
  printf '  %-36s %s\n' "${key}" "$(k get cm config-autoscaler -n knative-serving -o jsonpath="{.data.${key}}")"
done

k get pods -n knative-serving
k get pods -n kourier-system
log_ok "Knative ready, domain ${IP}.sslip.io, kourier NodePort $(k get svc kourier -n kourier-system -o jsonpath='{.spec.ports[?(@.name=="http2")].nodePort}')"
