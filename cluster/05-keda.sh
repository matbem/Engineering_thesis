#!/usr/bin/env bash
# KEDA - drives the 0 -> 1 -> 0 scaling of the retraining job from the RabbitMQ
# queue depth. Installed after kube-prometheus-stack so the chart's own
# ServiceMonitors (values/keda.yaml) can be enabled in a single install.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

banner "05 - KEDA ${KEDA_CHART_VERSION}"
require_cluster

helm_ repo add kedacore https://kedacore.github.io/charts --force-update >/dev/null
helm_ repo update kedacore >/dev/null

helm_ upgrade --install keda kedacore/keda \
  -n "${KEDA_NAMESPACE}" --create-namespace \
  --version "${KEDA_CHART_VERSION}" \
  -f "${VALUES_DIR}/keda.yaml" \
  --wait --timeout 10m

wait_deploys_available "${KEDA_NAMESPACE}" 300s
k get pods -n "${KEDA_NAMESPACE}"
k get servicemonitor -n "${KEDA_NAMESPACE}"
log_ok "KEDA ${KEDA_CHART_VERSION} ready with Prometheus ServiceMonitors"
