#!/usr/bin/env bash
# RabbitMQ cluster operator + the single-node broker the driver publishes the
# "new data block arrived" message to. Queue depth is the KEDA trigger.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

banner "08 - RabbitMQ operator ${RABBITMQ_OPERATOR_VERSION}"
require_cluster
ensure_namespace "${MINIO_NAMESPACE}"

k apply -f \
  "https://github.com/rabbitmq/cluster-operator/releases/download/${RABBITMQ_OPERATOR_VERSION}/cluster-operator.yml"
wait_for_condition condition=Available 300s deploy/rabbitmq-cluster-operator -n rabbitmq-system

# Pin the broker image so a newer operator release cannot change the broker
# version underneath a running experiment.
sed "s|image: rabbitmq:.*|image: ${RABBITMQ_IMAGE}|" \
  "${MANIFESTS_DIR}/platform/rabbitmq.yaml" | k apply -f -

wait_for_condition condition=AllReplicasReady 600s rabbitmqcluster/rabbitmq -n "${MINIO_NAMESPACE}"

# Full AMQP URL for the KEDA scaler (TriggerAuthentication key "host") and the trainer's
# AMQP_URL. Built from the operator-generated default user rather than its connection_string,
# which uses the short svc name and a trailing "/" vhost. Re-running keeps it in sync.
rmq_field() { k get secret rabbitmq-default-user -n "${MINIO_NAMESPACE}" -o jsonpath="{.data.$1}" | base64 -d; }
k create secret generic rabbitmq-amqp -n "${MINIO_NAMESPACE}" \
  --from-literal=host="amqp://$(rmq_field username):$(rmq_field password)@rabbitmq.${MINIO_NAMESPACE}.svc.cluster.local:5672" \
  --dry-run=client -o yaml | k apply -f - >/dev/null
log_ok "rabbitmq-amqp secret present in: ${MINIO_NAMESPACE}"

k get rabbitmqcluster -n "${MINIO_NAMESPACE}"
k get pods -n "${MINIO_NAMESPACE}" -l app.kubernetes.io/name=rabbitmq
log_ok "RabbitMQ ready at rabbitmq.${MINIO_NAMESPACE}.svc.cluster.local:5672"
log    "credentials: kubectl --context ${KUBE_CONTEXT} -n ${MINIO_NAMESPACE} get secret rabbitmq-default-user -o jsonpath='{.data.username}' | base64 -d"
