#!/usr/bin/env bash
# Measurement campaign runner (docs/plan-campaign.md CP10). Runs the steps of one day unattended: per step it
# checks the cluster is idle, runs the experiment, captures its Grafana panels and commits the result directory.
# A failed step is logged and skipped; re-run it later with `retry <step>`.
#
#   experiments/campaign.sh day1|day2 [--dry]        all steps of the day (--dry: smallest sizes, rehearsal)
#   experiments/campaign.sh retry <step> [--dry]     one step, e.g. retry e8
#   experiments/campaign.sh list                     step names
#
# Run inside tmux, with sleep/lid inhibited (a suspended laptop corrupts every timestamp):
#   systemd-inhibit --what=sleep:idle:handle-lid-switch --why=thesis-campaign \
#     ./experiments/campaign.sh day1 2>&1 | tee -a experiments/results/campaign-day1.tty.log
#
# Needs: source scripts/dev-env.sh in the same shell first (port-forwards, AWS_* for the driver).
set -uo pipefail
cd "$(dirname "$0")/.."
source versions.env
PY=.venv/bin/python
RUN_X="$PY experiments/run_x.py"
# Code tag of the campaign: set after the rehearsal (git tag $CODE_TAG); a code change needs a new tag.
CODE_TAG=measure-v2

DAY1_STEPS="l1_setup e1 e1_b1 e2_l2 e2_warmpod e2_l1 l1_teardown quickcheck e7 e8 e3b snapshot e3a"
DAY2_STEPS="e5 snapshot"

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 1 ] || usage
MODE=$1; shift
STEP_ARG=""
[ "$MODE" = retry ] && { STEP_ARG=${1:-}; shift || true; [ -n "$STEP_ARG" ] || usage; }
DRY=0
[ "${1:-}" = --dry ] && DRY=1
case "$MODE" in
  day1) STEPS=$DAY1_STEPS ;;
  day2) STEPS=$DAY2_STEPS ;;
  retry) STEPS=$STEP_ARG ;;
  list) echo "day1: $DAY1_STEPS"; echo "day2: $DAY2_STEPS"; exit 0 ;;
  *) usage ;;
esac
TAG=$([ $DRY = 1 ] && echo "-dry" || echo "")
LOG=experiments/results/campaign-${MODE}${TAG}.log
mkdir -p experiments/results

log() { printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die() { log "ABORT: $*"; exit 1; }

# --- step commands: full size | dry size ---------------------------------------------------------------
cmd() {
  local step=$1
  if [ $DRY = 0 ]; then
    case $step in
      l1_setup)    echo "experiments/l1_image.sh setup" ;;
      l1_teardown) echo "experiments/l1_image.sh teardown" ;;
      e1)          echo "$RUN_X x1 --levels L2,L1,L3 --batch 16 --reps 20" ;;
      e1_b1)       echo "$RUN_X x1 --levels L2,L3 --batch 1 --reps 10" ;;
      e2_l2)       echo "$RUN_X x2 --level L2 --reps 20" ;;
      e2_warmpod)  echo "$RUN_X x2 --level WARMPOD --reps 20" ;;
      e2_l1)       echo "$RUN_X x2 --level L1 --reps 20" ;;
      e7)          echo "$RUN_X x6 --reps 1 --infeasible 1" ;;
      e8)          echo "$RUN_X x7 --conditions S2,Smax,C1,C2 --reps 5" ;;
      e3b)         echo "$RUN_X x3b --runs 3" ;;
      e3a)         echo "$RUN_X x3a --w-s $E3A_W_S --control-point 1 --w-control-s $E3A_W_CONTROL_S" ;;
      e5)          echo "$RUN_X x4 --seeds 0,1,2" ;;
    esac
  else
    case $step in
      l1_setup)    echo "experiments/l1_image.sh setup" ;;
      l1_teardown) echo "experiments/l1_image.sh teardown" ;;
      e1)          echo "$RUN_X x1 --levels L2,L1,L3 --batch 16 --reps 2 --warm 2" ;;
      e1_b1)       echo "$RUN_X x1 --levels L2,L3 --batch 1 --reps 2 --warm 2" ;;
      e2_l2)       echo "$RUN_X x2 --level L2 --reps 2" ;;
      e2_warmpod)  echo "$RUN_X x2 --level WARMPOD --reps 2" ;;
      e2_l1)       echo "$RUN_X x2 --level L1 --reps 2" ;;
      e7)          echo "$RUN_X x6 --reps 1 --infeasible 1" ;;
      e8)          echo "$RUN_X x7 --conditions S2,Smax,C1,C2 --reps 1" ;;
      e3b)         echo "$RUN_X x3b --runs 1 --hold-s 30" ;;
      e3a)         echo "$RUN_X x3a --w-s $E3A_W_S --lw 1,4 --n 3 --control-point 1 --w-control-s $E3A_W_CONTROL_S" ;;
      e5)          echo "$RUN_X x4 --seeds 0,1 --blocks 0-2" ;;
    esac
  fi
}

# --- preflight (once per invocation) --------------------------------------------------------------------
preflight() {
  log "preflight ($MODE${TAG})"
  [ "$(kubectl config current-context)" = thesis ] || die "kubectl context is not thesis"
  (echo >/dev/tcp/127.0.0.1/9090) 2>/dev/null || die "no Prometheus port-forward: source scripts/dev-env.sh"
  (echo >/dev/tcp/127.0.0.1/3000) 2>/dev/null || die "no Grafana port-forward: source scripts/dev-env.sh"
  # MLflow is on the training and promotion path (registry: champion / candidate aliases, decision log)
  (echo >/dev/tcp/127.0.0.1/5000) 2>/dev/null || die "no MLflow port-forward: source scripts/dev-env.sh"
  curl -sf --max-time 5 http://localhost:5000/health >/dev/null || die "MLflow /health failed"
  [ -n "${AWS_ACCESS_KEY_ID:-}" ] || die "AWS_ACCESS_KEY_ID unset: source scripts/dev-env.sh"
  [ -s secrets/grafana-token ] || die "no Grafana token: $PY experiments/grafana.py token"
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    [ $DRY = 1 ] && log "WARN: uncommitted changes (allowed in --dry)" || die "git status not clean"
  fi
  # The code must be what $CODE_TAG tagged: HEAD = the tag plus result commits only (each step commits its
  # results, so HEAD moves past the tag after the first step; retry and day2 must still pass).
  if ! git rev-parse -q --verify "refs/tags/$CODE_TAG" >/dev/null \
     || ! git merge-base --is-ancestor "$CODE_TAG" HEAD \
     || ! git diff --quiet "$CODE_TAG" HEAD -- . ':(exclude,glob)experiments/**/results/**'; then
    [ $DRY = 1 ] && log "WARN: code is not tag $CODE_TAG (allowed in --dry)" \
      || die "code differs from tag $CODE_TAG (git tag $CODE_TAG after the rehearsal; a code change needs a new tag)"
  fi
  kubectl -n monitoring scale deploy monitoring-grafana-image-renderer --replicas=0 >/dev/null
  # Node memory: the minikube container's cgroup limit is the real ceiling (node allocatable shows the host).
  # 3 predictor pods (~560 MiB) + trainer 5Gi + 2 GiB headroom must fit next to the stack.
  read -r used limit < <(docker stats --no-stream --format '{{.MemUsage}}' "$MINIKUBE_PROFILE" | $PY -c '
import sys, re
u, l = sys.stdin.read().split("/")
f = lambda s: float(re.match(r"[\d.]+", s.strip()).group()) * {"KiB": 1/1024, "MiB": 1, "GiB": 1024}[re.search(r"[KMG]iB", s).group()]
print(int(f(u)), int(f(l)))')
  need=$((3 * 560 + 5 * 1024 + 2 * 1024))
  log "node memory: ${used} MiB used of ${limit} MiB, need ${need} MiB free"
  [ $((limit - used)) -ge $need ] || die "not enough memory headroom on the node"
  if swapon --show=USED --noheadings 2>/dev/null | grep -qv '^0B'; then
    log "WARN: host swap in use ($(swapon --show=USED --noheadings | tr -s ' ')): close other applications"
  fi
  experiments/warmup_gate.sh >>"$LOG" 2>&1 || die "warm-up gate failed"
  log "preflight ok, git $(git rev-parse --short HEAD)"
}

# New run directories of every experiment (experiments/<xN>/results/<run>)
result_dirs() { find experiments -mindepth 3 -maxdepth 3 -type d -path '*/results/*' -newer "$1" | sort; }

run_step() {
  local step=$1 command
  case $step in
    quickcheck)
      local dirs
      dirs=$(ls -d experiments/x1/results/x1-* experiments/x2/results/x2-* 2>/dev/null | sort | tail -n 6)
      log "quickcheck: $dirs"
      $PY experiments/quickcheck.py $dirs 2>&1 | tee -a "$LOG"
      log "quickcheck written; look at the PNGs now (Ctrl-C stops the campaign; continue later with retry <step>)"
      return 0 ;;
    snapshot)
      log "snapshot"
      $PY experiments/capture.py --snapshot >>"$LOG" 2>&1 || log "FAILED snapshot"
      return 0 ;;
  esac
  command=$(cmd "$step")
  [ -n "$command" ] || { log "unknown step $step"; return 1; }
  if [[ $step != l1_* ]]; then
    $RUN_X idle-check --wait-s 600 >>"$LOG" 2>&1 || { log "FAILED $step: cluster not idle"; return 1; }
  fi
  local marker
  marker=$(mktemp)
  log "START $step: $command"
  local t0=$SECONDS
  $command 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" != 0 ]; then
    log "FAILED $step: exit $rc after $((SECONDS - t0)) s"
    rm -f "$marker"
    return 1
  fi
  log "DONE $step in $((SECONDS - t0)) s"
  local dirs
  dirs=$(result_dirs "$marker")
  rm -f "$marker"
  for d in $dirs; do
    $PY experiments/capture.py --run-dir "$d" >>"$LOG" 2>&1 || log "WARN: capture incomplete for $d"
    $PY experiments/quickcheck.py "$d" 2>&1 | tee -a "$LOG"
    git add -f "$d" && git commit -q -m "results: $step${TAG} $(basename "$d")" -- "$d" \
      && log "committed $d" || log "WARN: commit failed for $d"
  done
}

preflight
FAILED=""
for step in $STEPS; do
  run_step "$step" || FAILED="$FAILED $step"
done
$RUN_X idle-check --wait-s 900 >>"$LOG" 2>&1 || log "WARN: cluster not idle at the end"
if [ -n "$FAILED" ]; then
  log "finished with failed steps:$FAILED   -> experiments/campaign.sh retry <step>"
  exit 1
fi
log "finished: all steps ok"
