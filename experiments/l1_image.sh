#!/usr/bin/env bash
# L1 (image not cached) needs a pull, and dev.local images exist only in the node's daemon: removing one
# makes the pod fail with ImagePullBackOff. So L1 runs use a registry container on the node.
# The pull crosses loopback, so it measures unpack + registry protocol, not a real network: state this.
#   setup    start the registry, push both images, let Knative skip tag resolution for it
#   evict    remove the image from the node's daemon (before each L1 repetition)
#   teardown stop the registry, put the dev.local tags back, undo the Knative change
set -euo pipefail
cd "$(dirname "$0")/.."
source versions.env
node() { minikube -p thesis ssh -- "$@"; }
REGISTRY=localhost:5000

case "$1" in
  setup)
    node "docker inspect l1-registry >/dev/null 2>&1 || docker run -d --name l1-registry -p 5000:5000 registry:3.0.0"
    for image in "$TRAINER_IMAGE" "$PREDICTOR_IMAGE"; do
      node "docker tag $image $REGISTRY/${image#dev.local/} && docker push -q $REGISTRY/${image#dev.local/}"
    done
    kubectl -n knative-serving patch cm config-deployment --type merge \
      -p "{\"data\":{\"registries-skipping-tag-resolving\":\"kind.local,ko.local,dev.local,$REGISTRY\"}}"
    ;;
  evict)   # $2: trainer | predictor. dev.local shares every layer, so both tags must go for a real pull.
    [ "$2" = trainer ] && image=$TRAINER_IMAGE || image=$PREDICTOR_IMAGE
    node "docker tag $image $REGISTRY/l1-keep:never 2>/dev/null; docker rmi -f $image $REGISTRY/${image#dev.local/} $REGISTRY/l1-keep:never >/dev/null 2>&1 || true"
    ;;
  teardown)
    for image in "$TRAINER_IMAGE" "$PREDICTOR_IMAGE"; do
      node "docker pull -q $REGISTRY/${image#dev.local/} && docker tag $REGISTRY/${image#dev.local/} $image"
    done
    node "docker rm -f l1-registry"
    kubectl -n knative-serving patch cm config-deployment --type json \
      -p '[{"op":"remove","path":"/data/registries-skipping-tag-resolving"}]'
    ;;
  *) echo "usage: $0 setup|evict <trainer|predictor>|teardown"; exit 2 ;;
esac
