# usage: source scripts/dev-env.sh   (run from the repo root; safe to re-source)
# Brings the session to "ready to upload blocks": port-forwards, env, mc alias, idempotent
# cluster setup, endpoint variables and a few helper functions. Prints UI logins at the end.

source versions.env   # TRAINER_IMAGE, PREDICTOR_IMAGE, MONITOR_IMAGE, VRESIZER_IMAGE, REGISTERED_MODEL, VRESIZE_*
DATA_DIR=data/eurosat

# --- context ---------------------------------------------------------------------------
if [ "$(kubectl config current-context)" != thesis ]; then
  echo "switching kubectl context to 'thesis'"
  kubectl config use-context thesis >/dev/null
fi

# --- port-forwards (subshells: no job-control noise, survive the sourcing shell's jobs) ---
pkill -f "kubectl.*port-forward.*svc/(minio|minio-console|mlflow|rabbitmq|monitoring-grafana|monitoring-kube-prometheus-prometheus) " 2>/dev/null
_forwards="pipeline/minio:9000:9000 pipeline/minio-console:9001:9001 pipeline/mlflow:5000:5000
           pipeline/rabbitmq:15672:15672 monitoring/monitoring-grafana:3000:80
           monitoring/monitoring-kube-prometheus-prometheus:9090:9090"  # namespace/service:local:remote
for fw in $_forwards; do
  IFS=: read -r _svc _local _remote <<<"$fw"
  (kubectl -n "${_svc%%/*}" port-forward "svc/${_svc##*/}" "$_local:$_remote" >/dev/null 2>&1 &)
done
for fw in $_forwards; do  # wait until every forward accepts connections
  IFS=: read -r _svc _local _remote <<<"$fw"
  for _ in $(seq 40); do (echo >/dev/tcp/127.0.0.1/$_local) 2>/dev/null && break; sleep 0.25; done
done
unset _forwards _svc _local _remote fw

# --- env + mc ------------------------------------------------------------------------------
export AWS_ACCESS_KEY_ID=$(kubectl get secret minio-creds -n pipeline -o jsonpath='{.data.AWS_ACCESS_KEY_ID}' | base64 -d)
export AWS_SECRET_ACCESS_KEY=$(kubectl get secret minio-creds -n pipeline -o jsonpath='{.data.AWS_SECRET_ACCESS_KEY}' | base64 -d)
# host-side MLflow clients (experiments/x4/reset_pipeline.py, the champion helper below)
export MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
export MLFLOW_TRACKING_URI=http://localhost:5000
mc alias set local http://localhost:9000 "$AWS_ACCESS_KEY_ID" "$AWS_SECRET_ACCESS_KEY" >/dev/null

# --- images (build only if missing from Minikube's daemon) -------------------------------
(
  eval "$(minikube -p thesis docker-env)"
  docker image inspect "$TRAINER_IMAGE" >/dev/null 2>&1 || docker build -q -t "$TRAINER_IMAGE" training/
  docker image inspect "$PREDICTOR_IMAGE" >/dev/null 2>&1 || docker build -q -t "$PREDICTOR_IMAGE" predictor/
  # Context = just the files it copies: the repo root also holds data/ and .venv/
  docker image inspect "$MONITOR_IMAGE" >/dev/null 2>&1 \
    || tar -c monitor/Dockerfile monitor/app.py training/compare_and_deploy.py training/registry.py \
       | docker build -q -t "$MONITOR_IMAGE" -f monitor/Dockerfile -
  docker image inspect "$VRESIZER_IMAGE" >/dev/null 2>&1 || docker build -q -t "$VRESIZER_IMAGE" vresizer/
)

# --- manifests (unchanged objects are no-ops, image tags + REGISTERED_MODEL from versions.env) + MinIO keys for KServe
for f in manifests/eurosat/*.yaml; do
  echo ---
  sed -e "s|image: ${TRAINER_IMAGE%:*}:.*|image: ${TRAINER_IMAGE}|" \
      -e "s|image: ${PREDICTOR_IMAGE%:*}:.*|image: ${PREDICTOR_IMAGE}|" \
      -e "s|image: ${MONITOR_IMAGE%:*}:.*|image: ${MONITOR_IMAGE}|" \
      -e "s|image: ${VRESIZER_IMAGE%:*}:.*|image: ${VRESIZER_IMAGE}|" \
      -e "s|{name: VRESIZE_MODE, value: .*}|{name: VRESIZE_MODE, value: \"${VRESIZE_MODE}\"}|" \
      -e "s|{name: CPU_MAX, value: .*}|{name: CPU_MAX, value: \"${VRESIZE_CPU_MAX}\"}|" \
      -e "s|{name: REGISTERED_MODEL, value: .*}|{name: REGISTERED_MODEL, value: ${REGISTERED_MODEL}}|" "$f"
done | kubectl apply -f - >/dev/null && scripts/sync-minio-secret.sh >/dev/null

# --- data: fixed test set in MinIO, sample requests locally --------------------------------
mc stat -q local/datasets/eurosat/test.npz >/dev/null 2>&1 \
  || mc cp -q "$DATA_DIR/test_full.npz" local/datasets/eurosat/test.npz >/dev/null
[ -f "$DATA_DIR/sample_request.json" ] || python3 scripts/make_sample_request.py >/dev/null
[ -f "$DATA_DIR/sample_request_10.json" ] \
  || python3 scripts/make_sample_request.py -n 10 --out "$DATA_DIR/sample_request_10.json" >/dev/null

# --- inference endpoint (Kourier NodePort + ksvc Host header) ------------------------------
export IP=$(minikube -p thesis ip)
export PORT=$(kubectl -n kourier-system get svc kourier -o jsonpath='{.spec.ports[?(@.name=="http2")].nodePort}')
export HOST=$(kubectl -n models get ksvc eurosat-predictor -o jsonpath='{.status.url}' 2>/dev/null | sed 's#http://##')
[ -n "$HOST" ] || export HOST=eurosat-predictor.models.$IP.sslip.io  # ISVC not created yet (no promotion so far)

# --- helpers ---------------------------------------------------------------------------------
block() {     # block 02 03 ...  -> upload blocks; only the monitor triggers training (experiments/x4/driver.py)
  for b in "$@"; do mc cp -q "$DATA_DIR/block_$b.npz" local/datasets/eurosat/blocks/ >/dev/null && echo "uploaded block_$b"; done
}
predict() {   # predict [request.json]  -> prediction + total time (Content-Type is required)
  curl -s -w '\n%{http_code} %{time_total}s\n' -H "Host: $HOST" -H 'Content-Type: application/json' \
    "http://$IP:$PORT/v1/models/eurosat:predict" -d @"${1:-$DATA_DIR/sample_request_10.json}"
}
lastjob() { kubectl -n pipeline get jobs -l scaledjob.keda.sh/name=eurosat-train --sort-by=.metadata.creationTimestamp -o name | tail -1; }
trainlog() { kubectl -n pipeline logs -f "$(lastjob)" | grep -vE 'git|GIT|Deprecation|torch.onnx|^$|^ +-|^Example|^All git|^This initial|\$GIT'; }
# champion [alias]  -> "<block> v<version> acc <static test accuracy> <storageUri>" from the MLflow Model Registry
champion() {
  curl -s "$MLFLOW_TRACKING_URI/api/2.0/mlflow/registered-models/alias?name=$REGISTERED_MODEL&alias=${1:-champion}" | python3 -c '
import json, sys
r = json.load(sys.stdin)
if "model_version" not in r:
    sys.exit("none (" + str(r.get("error_code")) + "); the first block sent by the driver bootstraps a champion")
v = r["model_version"]; t = {x["key"]: x["value"] for x in v.get("tags", [])}
print(t.get("block"), "v" + v["version"], "acc", t.get("static_test_accuracy"), t.get("storage_uri", v.get("source")))'
}

# --- summary -------------------------------------------------------------------------------
_sec() { kubectl -n "${3:-pipeline}" get secret "$1" -o jsonpath="{.data.$2}" | base64 -d; }
cat <<EOF

MLflow      http://localhost:5000    (no login)
Prometheus  http://localhost:9090    (no login)
Grafana     http://localhost:3000/d/eurosat-pipeline   $(_sec monitoring-grafana admin-user monitoring) / $(_sec monitoring-grafana admin-password monitoring)
RabbitMQ    http://localhost:15672   $(_sec rabbitmq-default-user username) / $(_sec rabbitmq-default-user password)
MinIO       http://localhost:9001    $(_sec minio rootUser) / $(_sec minio rootPassword)
Monitor     http://$IP:30081/targets  (no login)
Predict     http://$IP:$PORT  Host: $HOST

helpers:  block 02 [03 ...] | trainlog | champion [candidate] | predict [file] | lastjob
EOF
_ready='{.status.conditions[?(@.type=="Ready")].status}'
echo "ScaledJob ready=$(kubectl -n pipeline get scaledjob eurosat-train -o jsonpath="$_ready" 2>/dev/null)"
echo "ISVC      ready=$(kubectl -n models get isvc eurosat -o jsonpath="$_ready" 2>/dev/null || echo absent)"
echo "champion  $REGISTERED_MODEL $(champion 2>&1)"
unset -f _sec; unset _ready
