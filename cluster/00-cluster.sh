#!/usr/bin/env bash
# Minikube profile + host preflight. Idempotent: on an existing profile this
# just starts it (minikube ignores changed resource flags with a warning).
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

banner "00 - minikube profile '${MINIKUBE_PROFILE}'"

# --- host toolchain ---------------------------------------------------------
require_cmd minikube kubectl helm docker jq openssl curl

require_version minikube "$(minikube version --short 2>/dev/null | tr -d 'v')"            "${MIN_MINIKUBE_VERSION}"
require_version kubectl  "$(kubectl version --client -o json 2>/dev/null | jq -r '.clientVersion.gitVersion' | tr -d 'v')" "${MIN_KUBECTL_VERSION}"
require_version helm     "$(helm version --template '{{.Version}}' 2>/dev/null | tr -d 'v')" "${MIN_HELM_VERSION}"
require_version docker   "$(docker version --format '{{.Server.Version}}' 2>/dev/null)"   "${MIN_DOCKER_VERSION}"

docker info >/dev/null 2>&1 || die "the docker daemon is not reachable (driver=${MINIKUBE_DRIVER})"

# --- host capacity ----------------------------------------------------------
# minikube fails late and confusingly when the host cannot back the request.
host_cpus=$(nproc)
host_mem_gb=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
want_mem_gb=${MINIKUBE_MEMORY%[gG]}
[ "${host_cpus}" -ge "${MINIKUBE_CPUS}" ] \
  || die "MINIKUBE_CPUS=${MINIKUBE_CPUS} but the host only has ${host_cpus} cores (lower it in versions.env)"
[ "${host_mem_gb}" -gt "${want_mem_gb}" ] \
  || log_warn "MINIKUBE_MEMORY=${MINIKUBE_MEMORY} leaves the ${host_mem_gb}Gi host no headroom"
log_ok "host: ${host_cpus} cores, ${host_mem_gb}Gi RAM"

# --- start ------------------------------------------------------------------
log "starting minikube (k8s ${K8S_VERSION})"
minikube start \
  --profile "${MINIKUBE_PROFILE}" \
  --driver="${MINIKUBE_DRIVER}" \
  --container-runtime="${MINIKUBE_RUNTIME}" \
  --kubernetes-version="${K8S_VERSION}" \
  --cpus="${MINIKUBE_CPUS}" \
  --memory="${MINIKUBE_MEMORY}" \
  --disk-size="${MINIKUBE_DISK}" \
  --addons="$(echo "${MINIKUBE_ADDONS}" | tr ' ' ',')"

minikube profile "${MINIKUBE_PROFILE}"
kubectl config use-context "${MINIKUBE_PROFILE}" >/dev/null

# Reconcile addons on a pre-existing profile, where --addons is a no-op.
for addon in ${MINIKUBE_ADDONS}; do
  minikube addons list -p "${MINIKUBE_PROFILE}" -o json \
    | jq -e --arg a "${addon}" '.[$a].Status == "enabled"' >/dev/null 2>&1 \
    || minikube addons enable "${addon}" -p "${MINIKUBE_PROFILE}"
done

require_cluster
ensure_namespace ${CLUSTER_NAMESPACES}

# --- report -----------------------------------------------------------------
running_k8s=$(k get nodes -o jsonpath='{.items[0].status.nodeInfo.kubeletVersion}')
[ "${running_k8s}" = "${K8S_VERSION}" ] \
  || log_warn "node runs ${running_k8s} but versions.env pins ${K8S_VERSION}"

k get nodes -o wide
k get storageclass
log_ok "cluster ready at $(minikube ip -p "${MINIKUBE_PROFILE}")"
