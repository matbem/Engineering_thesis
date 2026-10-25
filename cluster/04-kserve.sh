#!/usr/bin/env bash
# KServe in Knative (Serverless) deployment mode.
#
# Three charts, all pinned to the same KSERVE_VERSION:
#   kserve-crd             - CRDs only, must be Established before the rest
#   kserve-resources       - controller, webhook, inferenceservice-config
#   kserve-runtime-configs - the built-in ClusterServingRuntimes
#
# The runtimes used to be shipped as kserve-cluster-resources.yaml and applied
# with `kubectl apply --server-side`. They are a chart since v0.20, so they are
# installed the same way as everything else - otherwise helm and kubectl each
# own a copy of the same objects.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

banner "04 - KServe ${KSERVE_VERSION} (${KSERVE_DEPLOYMENT_MODE} mode)"
require_cluster

k get ns knative-serving >/dev/null 2>&1 \
  || die "knative-serving not found - run cluster/03-knative.sh first"

helm_ upgrade --install kserve-crd oci://ghcr.io/kserve/charts/kserve-crd \
  --version "${KSERVE_VERSION}" \
  -n "${KSERVE_NAMESPACE}" --create-namespace \
  --wait --timeout 5m
k wait --for=condition=Established crd/inferenceservices.serving.kserve.io --timeout=120s

# Note: chart is 'kserve-resources', release is 'kserve'.
helm_ upgrade --install kserve oci://ghcr.io/kserve/charts/kserve-resources \
  --version "${KSERVE_VERSION}" \
  -n "${KSERVE_NAMESPACE}" \
  --set "kserve.controller.deploymentMode=${KSERVE_DEPLOYMENT_MODE}" \
  --wait --timeout 10m

helm_ upgrade --install kserve-runtime-configs oci://ghcr.io/kserve/charts/kserve-runtime-configs \
  --version "${KSERVE_VERSION}" \
  -n "${KSERVE_NAMESPACE}" \
  --wait --timeout 5m

# --- report -----------------------------------------------------------------
mode="$(k get configmap inferenceservice-config -n "${KSERVE_NAMESPACE}" \
        -o jsonpath='{.data.deploy}' | jq -r '.defaultDeploymentMode')"
[ "${mode}" = "${KSERVE_DEPLOYMENT_MODE}" ] \
  || die "defaultDeploymentMode is '${mode}', expected '${KSERVE_DEPLOYMENT_MODE}' - scale-to-zero will not work"
log_ok "defaultDeploymentMode=${mode}"

k get clusterservingruntime
k get pods -n "${KSERVE_NAMESPACE}"
