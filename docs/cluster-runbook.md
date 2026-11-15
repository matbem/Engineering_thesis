# Cluster runbook

How to build, check and tear down the local test bed. Versions and parameters
come from [`versions.env`](../versions.env) — see [versions.md](versions.md).

## Build everything

```bash
cluster/deploy-all.sh
```

From an empty machine this creates the minikube profile and installs every
component in dependency order, then runs the verifier. Roughly 20–30 minutes on
a cold cache, most of it pulling images.

Every step is idempotent (`helm upgrade --install` / `kubectl apply`), so this
is also the way to re-converge a cluster that has drifted, or to finish one that
failed halfway.

```bash
cluster/deploy-all.sh --list        # show the order
cluster/deploy-all.sh --from 04     # resume at step 04 and continue
cluster/deploy-all.sh --only 03 05  # just those steps
cluster/03-knative.sh               # or run one step directly
```

## Install order

| Step | Component | Depends on |
|---|---|---|
| `00-cluster.sh` | host preflight, minikube profile, namespaces, addons | — |
| `01-cert-manager.sh` | cert-manager | 00 |
| `02-monitoring.sh` | kube-prometheus-stack | 00 |
| `03-knative.sh` | Knative Serving + Kourier, autoscaler/metrics config, scrape targets | 02 (ServiceMonitor CRDs) |
| `04-kserve.sh` | KServe CRDs, controller, ClusterServingRuntimes | 01, 03 |
| `05-keda.sh` | KEDA + its ServiceMonitors | 02 |
| `06-minio.sh` | MinIO, buckets, `minio-creds` secret | 00 |
| `07-mlflow.sh` | MLflow image build + deployment (tracking server + model registry, SQLite, artifacts direct to `s3://mlflow`; `mlflow db upgrade` initContainer) | 06 |
| `08-rabbitmq.sh` | RabbitMQ operator + broker | 00 |
| `99-verify.sh` | read-only health and version check | all |

Two orderings are load-bearing:

* **Monitoring before Knative and KEDA.** Both register scrape targets that need
  the `ServiceMonitor`/`PodMonitor` CRDs. Installing monitoring last means
  installing KEDA twice and applying the Knative monitors as a separate manual
  step — which is how the earlier version of these scripts worked.
* **cert-manager before KServe.** KServe's admission webhook cannot start
  without its certificate, and the API server then rejects every
  `InferenceService`.

## Check the cluster

```bash
cluster/99-verify.sh
```

Read-only. Compares every installed version, the Knative autoscaler and
observability ConfigMaps, pod health and the registered scrape targets against
`versions.env`. Non-zero exit on any mismatch, so it can gate an experiment run.

## Everyday access

```bash
# Grafana (admin / cluster/secrets/grafana-admin-password)
kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80

# Prometheus
kubectl -n monitoring port-forward svc/monitoring-kube-prometheus-prometheus 9090:9090

# MLflow (experiments eurosat-training / eurosat-decisions, Models -> eurosat: aliases champion / candidate)
kubectl -n pipeline port-forward svc/mlflow 5000:5000
# Backup of the backend store (also part of experiments/lib/capture.py --snapshot)
kubectl -n pipeline exec deploy/mlflow -c mlflow -- python -c "import sqlite3; s=sqlite3.connect('/data/mlflow.db'); d=sqlite3.connect('/tmp/b.db'); s.backup(d)"
kubectl -n pipeline exec deploy/mlflow -c mlflow -- cat /tmp/b.db > mlflow.db

# RabbitMQ management UI
kubectl -n pipeline port-forward svc/rabbitmq 15672:15672

# MinIO, without exposing it on the host
cluster/mc.sh ls -r local/
cluster/mc.sh cp ./block-03.tar local/datasets/
```

Knative Services are reachable on the sslip.io domain wired up by
`03-knative.sh`:

```bash
IP=$(minikube ip -p thesis)
PORT=$(kubectl -n kourier-system get svc kourier -o jsonpath='{.spec.ports[?(@.name=="http2")].nodePort}')
curl -H "Host: <service>.<namespace>.${IP}.sslip.io" "http://${IP}:${PORT}/"
```

### Permanently deleting MLflow runs (`mlflow gc`)

Deleting a run or experiment (UI, `delete_run`, `delete_experiment`) only marks it `deleted`: it disappears from
the UI and searches, but its rows stay in `mlflow.db` and its files stay in `s3://mlflow/`. Usually that is enough.
`mlflow gc` removes both for good, which frees the space and makes a deleted experiment's name usable again.
Take a backup first (above).

```bash
# 1. Files first, with mc: gc's own S3 delete uses DeleteObjects, which MinIO 2024-12 rejects
#    (MissingContentMD5: it wants Content-MD5, boto3 >= 1.36 sends CRC32). gc skips empty folders.
cluster/mc.sh rm --recursive --force local/mlflow/<experiment id>/<run id>/
# 2. Then the rows (gc runs against the database, so inside the pod; it requires a tracking URI)
kubectl -n pipeline exec deploy/mlflow -c mlflow -- \
  mlflow gc --backend-store-uri sqlite:////data/mlflow.db --tracking-uri sqlite:////data/mlflow.db \
            --run-ids <run id>          # or --experiment-ids <id>; no ids = everything marked deleted
```

gc cannot process runs whose artifact URI is `mlflow-artifacts:/...` (experiments created before ML1, e.g.
`eurosat-resnet50`): resolving that scheme needs the server's artifact proxy, which is off (`--no-serve-artifacts`),
and gc 3.17 ignores `--artifacts-destination`. Pass `--run-ids` / `--experiment-ids` of `s3://` runs only. The
cleanup of 2026-11-15 left these marked deleted on purpose, with their files already removed by mc (a few KB of rows):
the experiments `smoke`, `kronos-dev`, `eurosat-dev`, `eurosat-calib`, `eurosat-incremental`, `spike-registry` and the
acceptance test runs in `eurosat-training` / `eurosat-decisions`.

## Secrets

Generated once, on first install, into `cluster/secrets/` (gitignored, mode
0600):

| File | Used by |
|---|---|
| `minio-root-password` | MinIO root user, mirrored into the `minio-creds` Secret in `pipeline` (KServe gets `models/minio-s3`) |
| `grafana-admin-password` | Grafana `admin` login |

**Never delete or regenerate these on a live cluster.** MinIO bakes its root
credentials into the PVC and Grafana keeps the admin password in its own
database, so a new value locks you out of data that is still there. The scripts
only generate a file when it is missing or empty.

## Upgrading a component

1. Change the pin in `versions.env`.
2. Re-run that step (`cluster/0X-....sh`) — or `cluster/deploy-all.sh` for all.
3. `cluster/99-verify.sh`.

Two cases need care:

* **Knative** — upgrade one minor at a time (1.20 → 1.21 → 1.22). Skipping a
  minor is unsupported. Check `KNATIVE_SERVING_VERSION` in KServe's install
  script first (see [versions.md](versions.md)); running ahead of KServe's
  tested version is how `InferenceService` reconciliation breaks.
* **Kubernetes** — changing `K8S_VERSION` on an existing profile makes minikube
  upgrade the control plane in place. Do it between experiment runs, never
  during one, and re-run `99-verify.sh` afterwards.

## Tear down

```bash
minikube delete -p thesis      # whole cluster, including all PVC data
```

To rebuild a single component instead, `helm uninstall <release> -n <ns>` and
re-run its step. Uninstalling cert-manager also removes its CRDs (the chart
installs them with `crds.enabled=true`), which deletes every `Certificate` in
the cluster — KServe's webhook included. Re-run `04-kserve.sh` after.

## Known deviations from `phase1_local_deployment.md`

The plan document was written against **k3d**; the cluster is built on
**minikube** with the `docker` driver, which was the fallback it allowed. The
component choices (Kourier over Istio, Knative + KServe + KEDA) are unchanged.
Image builds go straight into minikube's docker daemon via
`minikube docker-env`, so the plan's internal registry is not needed.
