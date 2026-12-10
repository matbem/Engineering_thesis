# Architecture

The system is a continuous-training / continuous-deployment (CT/CD) loop for an image classifier on a single-node
Kubernetes cluster (minikube). It scales cluster resources in three ways:

| Dimension | Mechanism | Component |
|---|---|---|
| Inference replicas, 0 → N → 0, request-driven | Knative autoscaler (KServe in Knative mode) | `predictor/` |
| Training Jobs, 0 → 1 → 0, event-driven | KEDA `ScaledJob` on a RabbitMQ queue | `training/` |
| CPU of a running training pod, in place | Prometheus alert → Alertmanager → `vresizer` → `pods/<p>/resize` | `vresizer/` |

The model is a ResNet-50 fine-tuned on EuroSAT (64×64 RGB satellite images, 10 classes). It is a realistic
workload generator, not the object of study.

## Overview

```mermaid
flowchart LR
    driver["driver (host)<br/>experiments/x4/driver.py"]
    subgraph models [namespace models]
        isvc["InferenceService eurosat<br/>predictor: ONNX Runtime"]
    end
    subgraph pipeline [namespace pipeline]
        monitor["monitor<br/>(FastAPI)"]
        rabbit[("RabbitMQ<br/>eurosat-retrain")]
        keda["KEDA ScaledJob<br/>eurosat-train"]
        job["training Job<br/>train.py"]
        mlflow["MLflow<br/>tracking + registry"]
        minio[("MinIO<br/>datasets, mlflow, monitor")]
        vresizer["vresizer<br/>(FastAPI)"]
    end
    subgraph monitoring [namespace monitoring]
        prom["Prometheus"]
        am["Alertmanager"]
        graf["Grafana"]
    end

    driver -- "GET /targets, POST /records, /block_done" --> monitor
    driver -- "predict requests (Kourier)" --> isvc
    driver -- "upload block" --> minio
    monitor -- "retrain message" --> rabbit
    rabbit --> keda --> job
    job -- "block, champion weights" --> minio
    job -- "run, model version, aliases" --> mlflow
    job -- "patch storageUri / canary" --> isvc
    isvc -- "storage-initializer pulls model.onnx" --> minio
    monitor -- "champion / candidate, decisions" --> mlflow
    monitor -- "promote / rollback" --> isvc
    prom -- "scrape" --> job & monitor & isvc
    prom -- "TrainerCpuStarved" --> am -- "webhook" --> vresizer
    vresizer -- "PATCH pods/resize" --> job
    graf --> prom
```

## Components

### Platform (`cluster/`, `manifests/platform/`)

Installed by `cluster/deploy-all.sh` in dependency order; every version and tunable comes from `versions.env`.

| Component | Role |
|---|---|
| minikube (docker driver) | Single node, 12 CPU / 16 GiB. Images are built straight into its docker daemon |
| cert-manager | Certificates for the KServe admission webhook |
| kube-prometheus-stack | Prometheus (10 s scrape), Alertmanager (routes `TrainerCpuStarved` to vresizer), Grafana with the dashboards in `manifests/platform/monitoring/` |
| Knative Serving + Kourier | Request-driven autoscaling and scale-to-zero of the predictor; Kourier is the ingress |
| KServe | `InferenceService` and `ServingRuntime` on top of Knative; downloads the model with its storage-initializer |
| KEDA | `ScaledJob` that starts one training Job per queued message |
| MinIO | S3 store: buckets `datasets` (data blocks, test set), `mlflow` (run artifacts), `monitor` (monitor state) |
| MLflow | Tracking server and model registry, SQLite backend; artifacts are written by clients directly to `s3://mlflow` |
| RabbitMQ | Queue `eurosat-retrain` between the monitor and KEDA |

### Predictor (`predictor/`, `manifests/eurosat/02-servingruntime.yaml`)

A KServe custom model server around ONNX Runtime. It takes raw 64×64×3 pixels and returns the predicted class and its
softmax confidence; resizing and normalisation are baked into the ONNX graph. The `InferenceService` `models/eurosat`
is created by the first training Job and runs with `minReplicas: 0`, `maxReplicas: 3`, a concurrency target of 1 and a
6 s stable window (`versions.env`). Tag routing exposes the champion (`prev-`) and the candidate (`latest-`) revisions
under their own URLs.

### Trainer (`training/`, `manifests/eurosat/05-scaledjob.yaml`)

One retrain message = one Job = one pod = one data block. `train.py`:

1. takes one message from `eurosat-retrain` without acknowledging it;
2. loads the champion's weights (MLflow alias `champion`; ImageNet weights for the first model);
3. fine-tunes on that block only, following the cgroup CPU quota with its thread count (`cgroup.py`), so an in-place
   resize takes effect without a restart;
4. exports ONNX, logs it to an MLflow run, registers a model version (`registry.py`);
5. deploys it (`compare_and_deploy.py`): the first model gets 100 % of the traffic and alias `champion`, every later
   one is deployed at a 0 % canary share (shadow only, reachable through its `latest-` tag) with alias `candidate`;
6. acknowledges the message. A Job that dies earlier leaves the message in the queue and the next Job retries it.

`telemetry.py` exposes phase timestamps, throughput and thread count to Prometheus and logs them as JSON lines.

### Monitor (`monitor/`, `manifests/eurosat/06-monitor.yaml`)

Online evaluation and the promotion decision. Live traffic is replayed by the driver in blocks; for each block:

- `GET /targets` returns the URLs to send traffic to: the champion only, or champion and candidate in shadow mode once
  the candidate's revision is Ready;
- `POST /records` stores per-image predictions and latencies in MinIO;
- `POST /block_done` reveals the labels. The monitor computes live accuracy, and if a candidate was served in shadow
  it compares the two models on the same images with an exact McNemar test plus a p95 latency SLO. A significant win
  promotes the candidate, anything else rolls it back. If the serving model's accuracy is below `TAU` or more than
  `DELTA` below its baseline, the monitor publishes a retrain message for this block.

Promotion state lives only in the MLflow registry (aliases); the monitor's working state lives in MinIO, so a restart
loses nothing.

### vresizer (`vresizer/`, `manifests/eurosat/07-vresizer.yaml`, `manifests/platform/monitoring/trainer-resize-rules.yaml`)

An in-place vertical CPU controller for the training pod. Prometheus fires `TrainerCpuStarved` when the trainer's CPU
usage stays above 85 % of its limit during the train phase; Alertmanager posts it to `/alert`. vresizer then adds one
core through the `resize` subresource (requests = limits, Guaranteed QoS), as long as

- the previous step raised throughput by at least 10 % (hill climbing),
- the pod stays at or below `CPU_MAX` (4, from the CPU scaling curve), and
- the node keeps enough free CPU for the predictor to scale out.

Its state (last resize, throughput before it, stop reason) is kept in pod annotations. Pods opt in with the label
`thesis.agh/vresize: "on"`.

## The CT/CD loop

```mermaid
sequenceDiagram
    participant D as driver
    participant M as monitor
    participant P as predictor
    participant Q as RabbitMQ / KEDA
    participant T as training Job
    participant R as MLflow registry

    D->>M: GET /targets
    M-->>D: champion URL (+ candidate URL in shadow mode)
    D->>P: replay block k (cold start from zero)
    D->>M: POST /records, POST /block_done (labels)
    alt candidate was in shadow
        M->>R: promote (alias champion) or reject
        M->>P: canaryTrafficPercent removed / 0
    end
    alt accuracy dropped
        M->>Q: retrain message for block k
        Q->>T: start Job (0 → 1)
        T->>R: new model version, alias candidate
        T->>P: new revision as canary
    end
    Note over D,P: block k+1: candidate evaluated in shadow against the champion
```

A model trained on block *k* is therefore always judged on block *k+1*, data it has not seen. Before each block the
driver waits for quiescence (no Job running, zero predictor pods), so every block starts with a cold start of each
model it serves.

Data comes from `data/make_blocks_images.py`: EuroSAT split into a fixed test set and 21 stratified blocks with seeded
covariate drift (haze, season shift) defined in `data/drift_schedule.yaml`.

## Measurement tooling (`experiments/`, `Results_analysis/`)

Every experiment has an entry point `experiments/<xN>/run.py`; all of them run through `experiments/lib/gateway.py`,
which applies one lifecycle: preflight checks → reset of the cluster to its baseline settings → warm-up → idle check
→ measurement → baseline again → post-processing and a git commit of the result directory.

| Experiment | What it measures |
|---|---|
| `x1` | Serving cold start: L1 (image pulled), L2 (image cached), L3 (`minReplicas: 1`) |
| `x2` | Training cold start from the retrain message to the first training step, L1 and L2 |
| `x3b` | Predictor pods and latency under a Poisson rate staircase 0 → 3 req/s → 0 |
| `x4` | The full CT/CD loop under drift, three trainer seeds |
| `x5` | Trainer throughput against CPU cores (sets `VRESIZE_CPU_MAX`) |
| `x7` | Resize controller against static CPU sizes |

Shared modules in `experiments/lib/`:

| Module | Role |
|---|---|
| `core.py` | Cluster access, result directories, serving and training helpers |
| `podwatch.py` | Watches pod events during a run and writes `podevents.csv` and the trainer telemetry |
| `phases.py` | Joins pod events with client timestamps into per-phase cold-start durations (`phases.csv`) |
| `loadgen.py` | Open-loop Poisson load generator |
| `l1_image.sh` | Evicts images from the node and serves them from a local registry for L1 runs |
| `capture.py`, `grafana.py` | Grafana annotations and panel export, Prometheus/MLflow snapshots |
| `quickcheck.py` | One summary plot per run for a first sanity check |

`Results_analysis/make_analysis.py` turns the run directories into the figures and CSV tables used in the thesis.
