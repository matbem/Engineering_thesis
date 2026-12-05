# Scaling Kubernetes cluster resources for CT/CD pipelines in machine learning

Code, configuration and measurement data of an engineering thesis (AGH University of Krakow). The repository contains a
complete continuous-training / continuous-deployment (CT/CD) pipeline on a local Kubernetes cluster and the
experiments that measure how it scales:

- **Inference**: KServe on Knative scales the model server from zero to several replicas and back with the request rate.
- **Training**: a KEDA `ScaledJob` starts one training Job per retrain request and scales back to zero.
- **Vertical resize**: a small controller grows the CPU of a running training pod in place when Prometheus reports it
  CPU-starved, without restarting it.

A monitor evaluates the served model on live traffic, requests retraining when accuracy drops under data drift, and
promotes a new model only after a paired statistical comparison in shadow mode. MLflow is the model registry.

See [`docs/architecture.md`](docs/architecture.md) for how the components work and interact, and
[`docs/operations.md`](docs/operations.md) for building the cluster and running the experiments.

## Repository layout

| Path | Contents |
|---|---|
| `cluster/` | Install scripts for the minikube cluster and every platform component, Helm values |
| `manifests/platform/` | MLflow, RabbitMQ, Prometheus rules, ServiceMonitors and Grafana dashboards |
| `manifests/eurosat/` | The pipeline: ServingRuntime, ScaledJob, monitor, vresizer, RBAC |
| `training/` | Training Job: fine-tuning, ONNX export, MLflow registration, deployment to KServe |
| `predictor/` | KServe model server (ONNX Runtime) |
| `monitor/` | Online evaluation, promotion decision, retrain requests |
| `vresizer/` | In-place vertical CPU controller for the training pod |
| `data/` | Dataset preparation: EuroSAT test set and data blocks with seeded drift |
| `experiments/` | One entry point per experiment (`x1` … `x7`), shared tooling in `lib/`, raw results in `<xN>/results/` |
| `Results_analysis/` | Figures and tables for the thesis, generated from the raw results |
| `scripts/` | Session setup (`dev-env.sh`), dashboard generator, helper scripts |
| `tests/` | Unit tests of the pipeline components and the measurement tooling |
| `versions.env` | Single source of every pinned version and tunable parameter |

## Stack

minikube (Kubernetes 1.34) · Knative Serving 1.20 with Kourier · KServe 0.20 · KEDA 2.20 · RabbitMQ 4.3 · MinIO ·
MLflow 3.17 · kube-prometheus-stack (Prometheus, Alertmanager, Grafana) · PyTorch 2.15 (CPU) · ONNX Runtime 1.31.
Exact pins are in [`versions.env`](versions.env).

## Requirements

- Linux host with about 12 free CPU cores, 16 GiB RAM for the cluster and 80 GB of disk
- `docker` ≥ 27, `minikube` ≥ 1.38, `kubectl` ≥ 1.34, `helm` ≥ 3.21, `jq`, `yq`, `curl`, `openssl`, MinIO client `mc`
- Python 3.12 and [`uv`](https://docs.astral.sh/uv/)

## Quick start

```bash
uv sync --all-groups                               # host environment in .venv/
cluster/deploy-all.sh                              # cluster and platform, ~20-30 min
.venv/bin/python data/make_blocks_images.py        # download EuroSAT, cut test set + 21 blocks
source scripts/dev-env.sh                          # port-forwards, images, pipeline manifests
```

Bootstrap the first model and send a few blocks through the loop:

```bash
.venv/bin/python experiments/x4/reset_pipeline.py
.venv/bin/python experiments/x4/driver.py --run-id demo --blocks 0-3 --results-dir /tmp
```

Grafana (`localhost:3000`) shows the pipeline, and MLflow (`localhost:5000`) shows the registered model versions and
the promotion decisions.

## Experiments

| Entry point | Question |
|---|---|
| `experiments/x1/run.py` | How long is a serving cold start with and without an image pull, and what does a standing pod save? |
| `experiments/x2/run.py` | How long does it take from a retrain message to the first training step? |
| `experiments/x3b/run.py` | How do predictor replicas and latency follow a changing request rate? |
| `experiments/x4/run.py` | Does the CT/CD loop detect drift, retrain and promote reliably, end to end? |
| `experiments/x5/run.py` | How does training throughput scale with CPU cores? |
| `experiments/x7/run.py` | Does the in-place resize controller beat static CPU sizing? |

Each accepts `--dry` for a short rehearsal. Raw results are committed under `experiments/<xN>/results/`; regenerate
the figures and tables with

```bash
.venv/bin/python Results_analysis/make_analysis.py
```

## Tests

```bash
.venv/bin/python -m pytest tests
```

The tests run without a cluster: S3, MLflow and the Kubernetes API are replaced by in-memory fakes.
