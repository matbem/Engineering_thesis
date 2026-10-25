#!/usr/bin/env bash
# Builds the whole cluster from nothing, in dependency order.
#
#   cluster/deploy-all.sh              # everything, then verify
#   cluster/deploy-all.sh --from 04    # resume at a step
#   cluster/deploy-all.sh --only 03 05 # just those steps
#   cluster/deploy-all.sh --list       # show the order and stop
#
# Every step is idempotent (helm upgrade --install / kubectl apply), so this is
# safe to re-run on a partially-built or already-running cluster.
#
# Order matters in two places:
#   02 monitoring before 03/05 - installs the ServiceMonitor and PodMonitor CRDs,
#      so Knative and KEDA can register scrape targets in a single pass.
#   01 cert-manager before 04  - KServe's webhook certificate is issued by it.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

# 99-verify.sh is not an install step - it runs once at the end.
mapfile -t STEPS < <(cd "${CLUSTER_DIR}" && ls [0-9][0-9]-*.sh | grep -v '^99-' | sort)

usage() { sed -n '/^#   cluster/,/^#$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

selected=("${STEPS[@]}")
case "${1:-}" in
  --list) [ $# -eq 1 ] || die "--list takes no arguments"; printf '%s\n' "${STEPS[@]}"; exit 0 ;;
  -h|--help) usage ;;
  --from)
    # Unrecognised trailing arguments must be an error, never silently dropped:
    # this script installs into a live cluster.
    [ $# -eq 2 ] || die "--from takes exactly one step number, e.g. --from 04"
    selected=()
    for s in "${STEPS[@]}"; do [ "${s:0:2}" \< "$2" ] || selected+=("$s"); done
    [ ${#selected[@]} -gt 0 ] || die "no step at or after: $2"
    ;;
  --only)
    [ $# -ge 2 ] || usage 1
    shift
    selected=()
    for want in "$@"; do
      case "${want}" in -*) die "--only takes step numbers, got '${want}'" ;; esac
      matched=0
      for s in "${STEPS[@]}"; do
        [ "${s:0:2}" = "${want}" ] && { selected+=("$s"); matched=1; }
      done
      [ "${matched}" -eq 1 ] || die "no step matched: ${want}"
    done
    ;;
  "") ;;
  *) die "unknown argument: $1 (try --help)" ;;
esac

start=$(date +%s)
trap 'log_err "failed in ${current:-?} after $(( $(date +%s) - start ))s"' ERR

for current in "${selected[@]}"; do
  step_start=$(date +%s)
  bash "${CLUSTER_DIR}/${current}"
  log_ok "${current} completed in $(( $(date +%s) - step_start ))s"
done

banner "all steps completed in $(( $(date +%s) - start ))s"
bash "${CLUSTER_DIR}/99-verify.sh"
