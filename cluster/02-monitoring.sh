#!/usr/bin/env bash
# kube-prometheus-stack. Installed BEFORE Knative/KServe/KEDA on purpose: it
# supplies the ServiceMonitor and PodMonitor CRDs, so every later component can
# register its scrape targets in one pass instead of being re-upgraded after.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

banner "02 - kube-prometheus-stack ${PROM_STACK_CHART_VERSION}"
require_cluster

PW_FILE="${SECRETS_DIR}/grafana-admin-password"
# Migrate the pre-rename file so an existing Grafana keeps its password - the
# chart writes the value into a Secret, but Grafana's own DB keeps the old one.
if [ ! -s "${PW_FILE}" ] && [ -s "${SECRETS_DIR}/grafana_admin_password" ]; then
  mv "${SECRETS_DIR}/grafana_admin_password" "${PW_FILE}"
  log_warn "renamed secrets/grafana_admin_password -> grafana-admin-password"
fi
ensure_secret_file "${PW_FILE}" openssl rand -base64 18

helm_ repo add prometheus-community https://prometheus-community.github.io/helm-charts --force-update >/dev/null
helm_ repo update prometheus-community >/dev/null

helm_ upgrade --install monitoring prometheus-community/kube-prometheus-stack \
  -n "${MONITORING_NAMESPACE}" --create-namespace \
  --version "${PROM_STACK_CHART_VERSION}" \
  -f "${VALUES_DIR}/kube-prometheus-stack.yaml" \
  --set "prometheus.prometheusSpec.scrapeInterval=${PROM_SCRAPE_INTERVAL}" \
  --set "prometheus.prometheusSpec.evaluationInterval=${PROM_SCRAPE_INTERVAL}" \
  --set "prometheus.prometheusSpec.retention=${PROM_RETENTION}" \
  --set "grafana.adminPassword=$(read_secret "${PW_FILE}")" \
  --set "grafana.imageRenderer.image.tag=${GRAFANA_RENDERER_TAG}" \
  --set "grafana.imageRenderer.image.sha=${GRAFANA_RENDERER_SHA}" \
  --wait --timeout 10m

wait_for_condition condition=Established 120s crd/servicemonitors.monitoring.coreos.com
wait_for_condition condition=Established 120s crd/podmonitors.monitoring.coreos.com

# The renderer only runs during experiments/lib/capture.py (see values file).
k -n "${MONITORING_NAMESPACE}" scale deploy monitoring-grafana-image-renderer --replicas=0 >/dev/null

k get pods -n "${MONITORING_NAMESPACE}"
log_ok "prometheus + grafana ready (scrape ${PROM_SCRAPE_INTERVAL}, retention ${PROM_RETENTION})"
log    "grafana:    kubectl --context ${KUBE_CONTEXT} -n ${MONITORING_NAMESPACE} port-forward svc/monitoring-grafana 3000:80"
log    "prometheus: kubectl --context ${KUBE_CONTEXT} -n ${MONITORING_NAMESPACE} port-forward svc/monitoring-kube-prometheus-prometheus 9090:9090"
log    "admin password: cluster/${SECRETS_DIR_NAME}/grafana-admin-password"
