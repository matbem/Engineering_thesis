#!/usr/bin/env bash
# Read-only health check: is every component present, healthy, and running the
# version versions.env pins? Exits non-zero on the first hard failure so it can
# gate an experiment run.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
set +e   # collect every problem instead of stopping at the first

banner "99 - verification"
require_cluster

fails=0
checks=0

check() { # check <label> <expected> <actual>
  checks=$((checks + 1))
  if [ "$2" = "$3" ]; then
    printf '  %s ok  %s%s  %s\n' "${_C_GREEN}" "${_C_RESET}" "$1" "$3"
  else
    printf '  %sFAIL%s  %s  expected %s, got %s\n' "${_C_RED}" "${_C_RESET}" "$1" "$2" "${3:-<missing>}"
    fails=$((fails + 1))
  fi
}

# Version of the chart behind release <1> in namespace <2>. helm reports
# "<chart-name>-<version>", and the chart name is not the release name
# (release "kserve" runs chart "kserve-resources"), so strip up to the last dash.
chart_version() { helm_ list -n "$2" -o json | jq -r --arg n "$1" '.[]|select(.name==$n)|.chart' | sed 's/.*-//'; }

log "versions"
check "kubernetes            " "${K8S_VERSION}"              "$(k get nodes -o jsonpath='{.items[0].status.nodeInfo.kubeletVersion}')"
# By label, not by name: the release may have been installed under another name
# (see CERT_MANAGER_RELEASE in versions.env), which prefixes every resource.
check "cert-manager          " "${CERT_MANAGER_VERSION}"     "$(k get deploy -n "${CERT_MANAGER_NAMESPACE}" -l app.kubernetes.io/name=cert-manager -o jsonpath='{.items[0].metadata.labels.app\.kubernetes\.io/version}')"
check "knative-serving       " "${KNATIVE_VERSION#knative-v}" "$(k get ns knative-serving -o jsonpath='{.metadata.labels.app\.kubernetes\.io/version}')"
check "net-kourier           " "${KOURIER_VERSION#knative-v}" "$(k get ns kourier-system -o jsonpath='{.metadata.labels.app\.kubernetes\.io/version}')"
check "kserve                " "${KSERVE_VERSION}"           "$(chart_version kserve "${KSERVE_NAMESPACE}")"
check "kserve-runtime-configs" "${KSERVE_VERSION}"           "$(chart_version kserve-runtime-configs "${KSERVE_NAMESPACE}")"
check "keda (chart)          " "${KEDA_CHART_VERSION}"       "$(chart_version keda "${KEDA_NAMESPACE}")"
check "minio (chart)         " "${MINIO_CHART_VERSION}"      "$(chart_version minio "${MINIO_NAMESPACE}")"
check "kube-prometheus-stack " "${PROM_STACK_CHART_VERSION}" "$(chart_version monitoring "${MONITORING_NAMESPACE}")"
check "mlflow                " "${MLFLOW_IMAGE}:${MLFLOW_VERSION}" "$(k get deploy mlflow -n "${MINIO_NAMESPACE}" -o jsonpath='{.spec.template.spec.containers[0].image}')"
check "rabbitmq operator     " "ghcr.io/rabbitmq/cluster-operator:${RABBITMQ_OPERATOR_VERSION#v}" "$(k get deploy rabbitmq-cluster-operator -n rabbitmq-system -o jsonpath='{.spec.template.spec.containers[0].image}')"

echo
log "configuration"
check "kserve deploy mode    " "${KSERVE_DEPLOYMENT_MODE}" "$(k get cm inferenceservice-config -n "${KSERVE_NAMESPACE}" -o jsonpath='{.data.deploy}' | jq -r '.defaultDeploymentMode')"
check "knative ingress class " "kourier.ingress.networking.knative.dev" "$(k get cm config-network -n knative-serving -o jsonpath='{.data.ingress-class}')"
check "scale-to-zero         " "${KN_ENABLE_SCALE_TO_ZERO}" "$(k get cm config-autoscaler -n knative-serving -o jsonpath='{.data.enable-scale-to-zero}')"
check "scale-to-zero grace   " "${KN_SCALE_TO_ZERO_GRACE_PERIOD}" "$(k get cm config-autoscaler -n knative-serving -o jsonpath='{.data.scale-to-zero-grace-period}')"
check "stable window         " "${KN_STABLE_WINDOW}" "$(k get cm config-autoscaler -n knative-serving -o jsonpath='{.data.stable-window}')"
check "knative metrics       " "${KN_METRICS_PROTOCOL}" "$(k get cm config-observability -n knative-serving -o jsonpath='{.data.metrics-protocol}')"
check "queue-proxy metrics   " "${KN_REQUEST_METRICS_PROTOCOL}" "$(k get cm config-observability -n knative-serving -o jsonpath='{.data.request-metrics-protocol}')"
check "prometheus scrape     " "${PROM_SCRAPE_INTERVAL}" "$(k get prometheus -n "${MONITORING_NAMESPACE}" -o jsonpath='{.items[0].spec.scrapeInterval}')"

echo
log "workloads"
not_ready=$(k get pods -A --no-headers 2>/dev/null \
  | awk '$4!="Running" && $4!="Completed" && $4!="Succeeded" {print "    " $1 "/" $2 "  " $4}')
if [ -z "${not_ready}" ]; then
  printf '  %s ok  %s all pods Running/Completed\n' "${_C_GREEN}" "${_C_RESET}"
else
  printf '  %sFAIL%s  pods not ready:\n%s\n' "${_C_RED}" "${_C_RESET}" "${not_ready}"
  fails=$((fails + 1))
fi

echo
log "scrape targets registered"
for m in "servicemonitor knative-autoscaler knative-serving" \
         "servicemonitor knative-activator knative-serving" \
         "podmonitor kourier-gateway kourier-system" \
         "podmonitor knative-queue-proxy ${MONITORING_NAMESPACE}" \
         "servicemonitor keda-operator ${KEDA_NAMESPACE}"; do
  set -- ${m}
  if k get "$1" "$2" -n "$3" >/dev/null 2>&1; then
    printf '  %s ok  %s%s/%s\n' "${_C_GREEN}" "${_C_RESET}" "$3" "$2"
  else
    printf '  %sFAIL%s  %s/%s missing\n' "${_C_RED}" "${_C_RESET}" "$3" "$2"
    fails=$((fails + 1))
  fi
done

echo
if [ "${fails}" -eq 0 ]; then
  log_ok "${checks} checks passed - cluster matches versions.env"
else
  log_err "${fails} check(s) failed"
fi
exit $(( fails > 0 ))
