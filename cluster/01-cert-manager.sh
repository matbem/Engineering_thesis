#!/usr/bin/env bash
# cert-manager - issues the webhook certificates KServe needs. Must be ready
# before KServe's webhook is installed, otherwise the API server rejects
# InferenceService admission.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

banner "01 - cert-manager ${CERT_MANAGER_VERSION}"
require_cluster

# Adopt an existing release regardless of the name it was installed under.
# Installing under a second name would leave two controllers fighting over the
# same CRDs and duplicated webhooks.
release="$(existing_release "${CERT_MANAGER_NAMESPACE}" cert-manager)"
if [ -n "${release}" ] && [ "${release}" != "${CERT_MANAGER_RELEASE}" ]; then
  log_warn "adopting existing helm release '${release}' instead of installing '${CERT_MANAGER_RELEASE}'"
  log_warn "to rename it: helm uninstall ${release} -n ${CERT_MANAGER_NAMESPACE} && re-run this script"
  CERT_MANAGER_RELEASE="${release}"
fi

helm_ repo add jetstack https://charts.jetstack.io --force-update >/dev/null
helm_ repo update jetstack >/dev/null

helm_ upgrade --install "${CERT_MANAGER_RELEASE}" jetstack/cert-manager \
  --namespace "${CERT_MANAGER_NAMESPACE}" --create-namespace \
  --version "${CERT_MANAGER_VERSION}" \
  --set crds.enabled=true \
  --wait --timeout 5m

wait_deploys_available "${CERT_MANAGER_NAMESPACE}" 180s
k get pods -n "${CERT_MANAGER_NAMESPACE}"
log_ok "cert-manager ${CERT_MANAGER_VERSION} ready (release '${CERT_MANAGER_RELEASE}')"
