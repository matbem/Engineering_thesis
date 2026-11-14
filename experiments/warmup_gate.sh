#!/usr/bin/env bash
# Run before measuring after a cluster restart: first starts after a reboot are slower (page cache,
# empty runtime caches). Checks the images are on the node, sends one throwaway request and one
# throwaway bench Job, then waits until everything has scaled back to zero.
# Needs: source scripts/dev-env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source versions.env

# The images the workloads reference now: dev.local/... normally, localhost:5000/... between l1_image.sh setup and
# teardown. An L1 image may be evicted (that is the point of L1): then the registry must be up to pull it back.
predictor=$(kubectl -n models get servingruntime onnx-lite -o jsonpath='{.spec.containers[0].image}')
trainer=$(kubectl -n pipeline get scaledjob eurosat-train -o jsonpath='{.spec.jobTargetRef.template.spec.containers[0].image}')
for image in "$trainer" "$predictor"; do
  if [[ $image == localhost:5000/* ]]; then
    [ "$(minikube -p thesis ssh -- docker inspect -f '{{.State.Running}}' l1-registry 2>/dev/null | tr -d '\r')" = true ] \
      || { echo "L1 image $image referenced but the l1-registry container is not running"; exit 1; }
  else
    minikube -p thesis ssh -- docker image inspect "$image" >/dev/null || { echo "missing on node: $image"; exit 1; }
  fi
done

# MLflow holds the registry (champion / candidate aliases): every training Job and every monitor decision needs it.
kubectl -n pipeline rollout status deploy/mlflow --timeout=60s >/dev/null || { echo "deploy/mlflow is not rolled out"; exit 1; }

.venv/bin/python experiments/run_x.py warmup

for _ in $(seq 300); do
  [ -z "$(kubectl get pods -n models -l serving.kserve.io/inferenceservice=eurosat -o name)" ] \
    && [ -z "$(kubectl get pods -n pipeline -l scaledjob.keda.sh/name=eurosat-train --field-selector=status.phase=Running -o name)" ] \
    && { echo "warm-up gate passed: all pods at zero"; exit 0; }
  sleep 2
done
echo "warm-up gate failed: pods still running"; exit 1
