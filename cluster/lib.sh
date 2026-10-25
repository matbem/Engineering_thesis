#!/usr/bin/env bash
# Common setup for every install script. Sourced, never executed.
#
#   source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
#
# Provides: strict mode, versions.env, logging, preflight checks, and kubectl/helm
# wrappers that are pinned to the thesis profile's context so a stray
# `kubectl config use-context` can never point an install at the wrong cluster.

set -euo pipefail

CLUSTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${CLUSTER_DIR}/.." && pwd)"
MANIFESTS_DIR="${REPO_ROOT}/manifests"
VALUES_DIR="${CLUSTER_DIR}/values"

# shellcheck source=../versions.env
source "${REPO_ROOT}/versions.env"

SECRETS_DIR="${CLUSTER_DIR}/${SECRETS_DIR_NAME}"
mkdir -p "${SECRETS_DIR}"
chmod 700 "${SECRETS_DIR}"

# --- logging ----------------------------------------------------------------
if [ -t 1 ]; then
  _C_BLUE=$'\033[94m'; _C_GREEN=$'\033[92m'; _C_RED=$'\033[91m'
  _C_YELLOW=$'\033[93m'; _C_RESET=$'\033[0m'
else
  _C_BLUE=''; _C_GREEN=''; _C_RED=''; _C_YELLOW=''; _C_RESET=''
fi

log()      { printf '%s==>%s %s\n'  "${_C_BLUE}"   "${_C_RESET}" "$*"; }
log_ok()   { printf '%s  ok%s %s\n' "${_C_GREEN}"  "${_C_RESET}" "$*"; }
log_warn() { printf '%swarn%s %s\n' "${_C_YELLOW}" "${_C_RESET}" "$*" >&2; }
log_err()  { printf '%s err%s %s\n' "${_C_RED}"    "${_C_RESET}" "$*" >&2; }
die()      { log_err "$*"; exit 1; }

# --- preflight --------------------------------------------------------------
require_cmd() {
  for c in "$@"; do
    command -v "$c" >/dev/null 2>&1 || die "required command not found: $c"
  done
}

# version_at_least <have> <want>  -> 0 when have >= want (dotted numeric compare)
version_at_least() {
  [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]
}

require_version() {
  local name="$1" have="$2" want="$3"
  [ -n "${have}" ] || { log_warn "could not determine ${name} version, skipping check"; return 0; }
  version_at_least "${have}" "${want}" \
    || die "${name} ${have} is older than the required ${want}"
  log_ok "${name} ${have} (>= ${want})"
}

# --- cluster-pinned wrappers ------------------------------------------------
# Every script talks to the cluster through these, so the target is explicit.
KUBE_CONTEXT="${MINIKUBE_PROFILE}"

k()    { kubectl --context "${KUBE_CONTEXT}" "$@"; }
helm_() { helm --kube-context "${KUBE_CONTEXT}" "$@"; }

require_cluster() {
  kubectl config get-contexts "${KUBE_CONTEXT}" >/dev/null 2>&1 \
    || die "kube context '${KUBE_CONTEXT}' not found - run cluster/00-cluster.sh first"
  k cluster-info >/dev/null 2>&1 \
    || die "cluster '${KUBE_CONTEXT}' is not reachable - run cluster/00-cluster.sh first"
}

ensure_namespace() {
  for ns in "$@"; do
    k create namespace "$ns" --dry-run=client -o yaml | k apply -f - >/dev/null
  done
}

# Name of the helm release in <ns> whose chart is <chart-prefix>-*, if any.
# Lets an install adopt a release that was created under a different name
# instead of silently deploying a second copy of the same component.
existing_release() {
  local ns="$1" chart_prefix="$2"
  helm_ list -n "$ns" -o json 2>/dev/null \
    | jq -r --arg p "${chart_prefix}-" '.[] | select(.chart | startswith($p)) | .name' \
    | head -1
}

# Read a secret file, stripping the trailing newline `openssl` leaves behind.
read_secret() { tr -d '\n\r' < "$1"; }

# Create <file> with <generator> output on first run only. Secrets that are
# baked into a PVC (MinIO root, Grafana admin) must never be regenerated.
ensure_secret_file() {
  local file="$1"; shift
  if [ ! -s "${file}" ]; then
    "$@" > "${file}"
    chmod 600 "${file}"
    log_ok "generated $(basename "${file}")"
  fi
}

wait_rollout() {
  local ns="$1" kind_name="$2" timeout="${3:-300s}"
  k rollout status "${kind_name}" -n "${ns}" --timeout="${timeout}"
}

# kubectl wait on ONE named resource, tolerating it not existing yet. A freshly
# applied operator manifest takes a moment to register its objects.
wait_for_condition() {
  local cond="$1" timeout="$2" resource="$3"; shift 3
  local deadline=$(( $(date +%s) + 60 ))
  until k get "${resource}" "$@" >/dev/null 2>&1; do
    [ "$(date +%s)" -lt "${deadline}" ] || die "timed out waiting for ${resource} to appear"
    sleep 2
  done
  k wait --for="${cond}" --timeout="${timeout}" "${resource}" "$@"
}

# Wait until every Deployment in <ns> reports Available.
# Note: `kubectl wait` accepts --all, `kubectl get` does not - so the
# existence check has to be done by listing, not by re-using the wait args.
wait_deploys_available() {
  local ns="$1" timeout="${2:-300s}"
  local deadline=$(( $(date +%s) + 60 ))
  until [ -n "$(k get deploy -n "${ns}" -o name 2>/dev/null)" ]; do
    [ "$(date +%s)" -lt "${deadline}" ] || die "no deployments appeared in namespace ${ns}"
    sleep 2
  done
  k wait --for=condition=Available --timeout="${timeout}" deploy --all -n "${ns}"
}

# Wait for every Deployment in <ns> to finish rolling. Unlike the Available
# condition, this does not pass while the old ReplicaSet is still serving.
wait_deploys_rolled() {
  local ns="$1" timeout="${2:-300s}"
  local d
  for d in $(k get deploy -n "${ns}" -o name); do
    k rollout status "${d}" -n "${ns}" --timeout="${timeout}"
  done
}

banner() {
  printf '\n%s============================================================%s\n' "${_C_BLUE}" "${_C_RESET}"
  printf '%s %s%s\n'   "${_C_BLUE}" "$*" "${_C_RESET}"
  printf '%s============================================================%s\n\n' "${_C_BLUE}" "${_C_RESET}"
}
