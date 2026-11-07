#!/usr/bin/env bash
# Run before measuring after a cluster restart: first starts after a reboot are slower (page cache,
# empty runtime caches). Checks the images are on the node, sends one throwaway request and one
# throwaway bench Job, then waits until everything has scaled back to zero.
# Needs: source scripts/dev-env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source versions.env

for image in "$TRAINER_IMAGE" "$PREDICTOR_IMAGE"; do
  minikube -p thesis ssh -- docker image inspect "$image" >/dev/null || { echo "missing on node: $image"; exit 1; }
done

.venv/bin/python experiments/run_x.py warmup

for _ in $(seq 300); do
  [ -z "$(kubectl get pods -n models -l serving.kserve.io/inferenceservice=eurosat -o name)" ] \
    && [ -z "$(kubectl get pods -n pipeline -l scaledjob.keda.sh/name=eurosat-train --field-selector=status.phase=Running -o name)" ] \
    && { echo "warm-up gate passed: all pods at zero"; exit 0; }
  sleep 2
done
echo "warm-up gate failed: pods still running"; exit 1
