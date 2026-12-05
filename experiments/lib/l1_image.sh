#!/usr/bin/env bash
# L1 (image not cached) needs a pull, and dev.local images exist only in the node's daemon: removing one
# makes the pod fail with ImagePullBackOff. So L1 runs use a registry container on the node.
# The pull crosses loopback, so it measures unpack + registry protocol, not a real network: state this.
#   setup    start the registry, push both images, let Knative skip tag resolution for it, and point the
#            ServingRuntime + ScaledJob at localhost:5000/... (same image ID; IfNotPresent keeps L2 cached)
#   evict    remove the image from the node's daemon (before each L1 repetition) and check it is gone
#   Exited containers (finished Job pods, old revisions) keep an image alive: `docker rmi -f` then only drops the
#   tag and the next "pull" takes 68 ms (rehearsal 2026-11-08). So evict removes those containers first, and setup
#   removes the older trainer/predictor versions, which share the large layers (torch) with the current ones.
#   It also removes untagged (dangling) older builds and empties the node's build cache, which holds the same layers. The python base layers shared with
#   running images (monitor, vresizer) stay: L1 pulls the image's own layers.
#   teardown point both back at dev.local/..., put the dev.local tags back, stop the registry, undo the Knative change
set -euo pipefail
cd "$(dirname "$0")/../.."
source versions.env
node() { minikube -p thesis ssh -- "$@"; }
REGISTRY=localhost:5000

# Node-side shell: drop_image <ref>... removes the stopped containers that use each image, then the image.
# Fails when a running container still uses it (an evict with a pod still up would measure nothing).
DROP='drop_image() {
  for ref in "$@"; do
    id=$(docker image inspect -f "{{.Id}}" "$ref" 2>/dev/null) || continue
    if [ -n "$(docker ps -q --filter ancestor="$id")" ]; then echo "image $ref is used by a running container"; return 1; fi
    docker ps -aq --filter ancestor="$id" | xargs -r docker rm >/dev/null
    docker rmi -f "$id" >/dev/null
    if docker image inspect "$id" >/dev/null 2>&1; then echo "image $ref ($id) is still on the node"; return 1; fi
  done
}'

# Untagged (dangling) builds: rebuilding an image under the same tag leaves the previous build behind without a tag. It
# shares the torch / onnxruntime layers with the current image, so an L1 "pull" finds them on disk (165 ms for the
# 1.6 GB trainer, 2026-11-15). Stopped containers of such a build are removed with it; one in use stays (reported).
# Only local builds (no RepoDigests) go: images pulled by digest (Knative queue-proxy, grafana-image-renderer, ...) are
# also untagged, and removing them made the next predictor pod re-pull queue-proxy behind the renderer (X2, 2026-11-16).
PRUNE='prune_dangling() {
  for id in $(docker images -q --filter dangling=true); do
    [ -n "$(docker image inspect -f "{{join .RepoDigests \" \"}}" $id)" ] && continue
    if [ -n "$(docker ps -q --filter ancestor=$id)" ]; then echo "dangling image $id kept: a running container uses it"; continue; fi
    docker ps -aq --filter ancestor=$id | xargs -r docker rm >/dev/null
    docker rmi -f $id >/dev/null 2>&1 || echo "dangling image $id could not be removed"
  done
}'

# $1 = predictor image, $2 = trainer image. The ISVC annotation makes KServe re-render the predictor with the
# runtime's new image (a runtime change alone is not reconciled); this creates one new revision.
use_images() {
  kubectl -n models patch servingruntime onnx-lite --type json \
    -p "[{\"op\":\"replace\",\"path\":\"/spec/containers/0/image\",\"value\":\"$1\"}]" >/dev/null
  kubectl -n models annotate isvc eurosat --overwrite "thesis.agh/predictor-image=${1//[:\/]/_}" >/dev/null
  kubectl -n pipeline patch scaledjob eurosat-train --type json \
    -p "[{\"op\":\"replace\",\"path\":\"/spec/jobTargetRef/template/spec/containers/0/image\",\"value\":\"$2\"}]" >/dev/null
  for _ in $(seq 120); do
    rev=$(kubectl -n models get isvc eurosat -o jsonpath='{.status.components.predictor.latestReadyRevision}')
    [ "$(kubectl -n models get revision "$rev" -o jsonpath='{.spec.containers[0].image}' 2>/dev/null)" = "$1" ] \
      && { echo "predictor revision $rev uses $1; trainer uses $2"; return 0; }
    sleep 2
  done
  echo "the predictor revision did not switch to $1"; exit 1
}

case "$1" in
  setup)
    node "docker inspect l1-registry >/dev/null 2>&1 || docker run -d --name l1-registry -p 5000:5000 registry:3.0.0"
    # Older versions share the torch / onnxruntime layers with the current images: remove them once.
    old=$(node "docker images --format '{{.Repository}}:{{.Tag}}' | grep -E '/thesis/eurosat-(trainer|predictor):' \
      | grep -vxF -e $TRAINER_IMAGE -e $PREDICTOR_IMAGE -e $REGISTRY/${TRAINER_IMAGE#dev.local/} \
                  -e $REGISTRY/${PREDICTOR_IMAGE#dev.local/} || true" | tr -d '\r' | xargs)
    if [ -n "$old" ]; then
      echo "removing older images: $old"
      node "$DROP; drop_image $old"
    fi
    node "$PRUNE; prune_dangling"
    # BuildKit (images are built on the node) keeps its cache in the same layer store: with it, a pull after
    # evict reported every layer "Already exists" (0.14 s for 1.6 GB). Next image build starts from scratch.
    node "docker builder prune -af >/dev/null"
    for image in "$TRAINER_IMAGE" "$PREDICTOR_IMAGE"; do
      node "docker tag $image $REGISTRY/${image#dev.local/} && docker push -q $REGISTRY/${image#dev.local/}"
    done
    kubectl -n knative-serving patch cm config-deployment --type merge \
      -p "{\"data\":{\"registries-skipping-tag-resolving\":\"kind.local,ko.local,dev.local,$REGISTRY\"}}"
    use_images "$REGISTRY/${PREDICTOR_IMAGE#dev.local/}" "$REGISTRY/${TRAINER_IMAGE#dev.local/}"
    ;;
  evict)   # $2: trainer | predictor. dev.local shares every layer, so both tags must go for a real pull.
    [ "$2" = trainer ] && image=$TRAINER_IMAGE || image=$PREDICTOR_IMAGE
    node "$DROP; drop_image $REGISTRY/${image#dev.local/} $image"
    ;;
  teardown)
    for image in "$TRAINER_IMAGE" "$PREDICTOR_IMAGE"; do
      node "docker pull -q $REGISTRY/${image#dev.local/} && docker tag $REGISTRY/${image#dev.local/} $image"
    done
    use_images "$PREDICTOR_IMAGE" "$TRAINER_IMAGE"
    node "docker rm -f l1-registry"
    kubectl -n knative-serving patch cm config-deployment --type json \
      -p '[{"op":"remove","path":"/data/registries-skipping-tag-resolving"}]'
    ;;
  *) echo "usage: $0 setup|evict <trainer|predictor>|teardown"; exit 2 ;;
esac
