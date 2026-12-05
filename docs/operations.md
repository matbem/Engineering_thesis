# Operations

How to build the cluster, deploy the pipeline, run the experiments and tear everything down. Versions and parameters
come from [`versions.env`](../versions.env).

## Build the cluster

```bash
cluster/deploy-all.sh
```

From an empty machine this creates the minikube profile `thesis` and installs every component in dependency order,
then runs the verifier. About 20–30 minutes on a cold cache, mostly image pulls. Every step is idempotent
(`helm upgrade --install` / `kubectl apply`), so the same command re-converges a cluster that has drifted or finishes
one that failed halfway.

```bash
cluster/deploy-all.sh --list        # show the order
cluster/deploy-all.sh --from 04     # resume at step 04 and continue
cluster/deploy-all.sh --only 03 05  # just those steps
cluster/03-knative.sh               # or run one step directly
```

| Step | Component | Depends on |
|---|---|---|
| `00-cluster.sh` | host preflight, minikube profile, namespaces, addons | — |
| `01-cert-manager.sh` | cert-manager | 00 |
| `02-monitoring.sh` | kube-prometheus-stack | 00 |
| `03-knative.sh` | Knative Serving + Kourier, autoscaler/metrics config, scrape targets | 02 (ServiceMonitor CRDs) |
| `04-kserve.sh` | KServe CRDs, controller, ClusterServingRuntimes | 01, 03 |
| `05-keda.sh` | KEDA + its ServiceMonitors | 02 |
| `06-minio.sh` | MinIO, buckets, `minio-creds` secret | 00 |
| `07-mlflow.sh` | MLflow image build + deployment | 06 |
| `08-rabbitmq.sh` | RabbitMQ operator + broker | 00 |
| `99-verify.sh` | read-only health and version check | all |

Two orderings matter: monitoring goes before Knative and KEDA, because both register scrape targets that need the
`ServiceMonitor`/`PodMonitor` CRDs; cert-manager goes before KServe, whose admission webhook needs its certificate.

`cluster/99-verify.sh` compares every installed version, the Knative ConfigMaps, pod health and the scrape targets
against `versions.env` and exits non-zero on any mismatch.

## Deploy the pipeline

Prepare the data once (downloads EuroSAT, writes `data/eurosat/`):

```bash
.venv/bin/python data/make_blocks_images.py
```

Then, in every shell session:

```bash
source scripts/dev-env.sh
```

This switches to the `thesis` context, starts the port-forwards (MinIO 9000/9001, MLflow 5000, RabbitMQ 15672,
Grafana 3000, Prometheus 9090), exports the MinIO and MLflow variables, builds any missing pipeline image into
minikube, applies `manifests/eurosat/` with the image tags from `versions.env`, uploads the test set and prints the
logins. It also defines helpers: `block 02 03` (upload blocks), `predict [file]`, `trainlog`, `champion [candidate]`,
`lastjob`.

After changing code in `training/`, `predictor/`, `monitor/` or `vresizer/`, bump the image tag in `versions.env`
and re-source `dev-env.sh`: it only builds images that are missing.

### Bootstrap a champion

The `InferenceService` is created by the first training Job. Before any experiment other than `x4` (~12 min):

```bash
.venv/bin/python experiments/x4/reset_pipeline.py
.venv/bin/python experiments/x4/driver.py --run-id bootstrap --blocks 0-0 --results-dir /tmp
trainlog          # follow the bootstrap Job
champion          # block_00 v1 ... s3://mlflow/...
```

`x4` archives its lineage after each seed (the registered model is renamed to `eurosat-<run id>`), so bootstrap again
after an `x4` run.

## Run an experiment

```bash
.venv/bin/python experiments/x1/run.py --dry      # smallest sizes, nothing committed
.venv/bin/python experiments/x1/run.py            # full size
```

For long runs use `tmux` and `systemd-inhibit --what=sleep:idle:handle-lid-switch <command>`: a suspended host
corrupts timestamps. Every `run.py` goes through `experiments/lib/gateway.py`:

1. **Preflight**: kubectl context, port-forwards, MLflow health, Grafana token, free node memory. A full run needs a
   clean `git status`, because results are committed against that code.
2. **Baseline**: the ScaledJob and the `InferenceService` are reset to their default settings, and the deployed
   images are checked against `versions.env`.
3. **Warm-up** and **idle check**: images on the node, zero predictor pods, no training Job, empty retrain queue.
4. **Measurement**, then the baseline again (also after a failure).
5. **Post-processing** of each result directory: `phases.csv` (x1, x2, x4), Grafana panels, `quickcheck.png`, and a
   `git commit`. `--no-capture` and `--no-commit` skip the last two.

| Entry point | Full size | Time |
|---|---|---|
| `x1/run.py` | levels L2, L1, L3 interleaved, batch 1, 20 reps | ~1 h |
| `x2/run.py` | levels L2, L1 interleaved, 20 reps | ~45 min |
| `x3b/run.py` | 3 runs, 1/60 … 3 req/s, 240 s per level, up and down | ~2.3 h |
| `x4/run.py` | seeds 0, 1, 2, blocks 0–20 | ~3.5 h |
| `x5/run.py` | 1, 2, 3, 4, 6, 8 cores, 5 reps | ~1 h |
| `x7/run.py` | S2, S3, Smax, C1, C2, 5 reps | ~3 h 15 min |

Results go to `experiments/<xN>/results/<run id>/`; the log of every invocation is appended to
`experiments/<xN>/results/gateway.log`. A failed run is not committed: delete its directory before retrying.

Single steps:

```bash
.venv/bin/python experiments/lib/gateway.py preflight
.venv/bin/python experiments/lib/gateway.py idle-check
.venv/bin/python experiments/lib/gateway.py serving-config        # ISVC back to the versions.env settings
.venv/bin/python experiments/lib/capture.py --run-dir <dir>       # (re)capture Grafana panels of one run
.venv/bin/python experiments/lib/capture.py --snapshot            # Prometheus TSDB + MLflow DB -> experiments/snapshots/
.venv/bin/python experiments/lib/phases.py <dir>                  # cold-start phases of an x1/x2/x4 run
experiments/lib/l1_image.sh teardown                              # if an L1 run died before its teardown
```

Figures and tables for the thesis: `.venv/bin/python Results_analysis/make_analysis.py`.

## Everyday access

With `dev-env.sh` sourced, the UIs are on localhost: MLflow `:5000` (Models → `eurosat`, aliases `champion` /
`candidate`), Prometheus `:9090`, Grafana `:3000`, RabbitMQ `:15672`, MinIO console `:9001`; the monitor is on
NodePort `30081`. MinIO from the shell without a port-forward: `cluster/mc.sh ls -r local/`.

Knative services are reachable through Kourier on the sslip.io domain:

```bash
IP=$(minikube ip -p thesis)
PORT=$(kubectl -n kourier-system get svc kourier -o jsonpath='{.spec.ports[?(@.name=="http2")].nodePort}')
curl -H "Host: <service>.<namespace>.${IP}.sslip.io" "http://${IP}:${PORT}/"
```

Back up the MLflow backend store:

```bash
kubectl -n pipeline exec deploy/mlflow -c mlflow -- python -c "import sqlite3; s=sqlite3.connect('/data/mlflow.db'); d=sqlite3.connect('/tmp/b.db'); s.backup(d)"
kubectl -n pipeline exec deploy/mlflow -c mlflow -- cat /tmp/b.db > mlflow.db
```

Deleting an MLflow run only marks it deleted. To remove it for good, delete its files first with `mc` (MinIO rejects
the batch delete `mlflow gc` uses), then run `gc` inside the pod:

```bash
cluster/mc.sh rm --recursive --force local/mlflow/<experiment id>/<run id>/
kubectl -n pipeline exec deploy/mlflow -c mlflow -- \
  mlflow gc --backend-store-uri sqlite:////data/mlflow.db --tracking-uri sqlite:////data/mlflow.db --run-ids <run id>
```

## Secrets

Generated once into `cluster/secrets/` (gitignored, mode 0600): `minio-root-password` and `grafana-admin-password`.
Never delete or regenerate them on a live cluster: MinIO keeps its root credentials in the PVC and Grafana keeps the
admin password in its database, so a new value locks you out. KServe reads the MinIO keys from `models/minio-s3`,
kept in sync by `scripts/sync-minio-secret.sh`.

## Upgrading a component

1. Change the pin in `versions.env`.
2. Re-run that step (`cluster/0X-....sh`), or `cluster/deploy-all.sh`.
3. `cluster/99-verify.sh`.

Upgrade Knative one minor at a time and not past the version KServe is tested against. Changing `K8S_VERSION`
upgrades the control plane in place: do it between experiment runs, never during one.

## Tear down

```bash
minikube delete -p thesis      # whole cluster, including all PVC data
```

To rebuild one component, `helm uninstall <release> -n <ns>` and re-run its step. Uninstalling cert-manager also
removes its CRDs and every `Certificate`, KServe's included: re-run `04-kserve.sh` afterwards.
