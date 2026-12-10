# Scaling Kubernetes cluster resources for CT/CD pipelines in machine learning

Showcase repository of an engineering thesis (AGH University of Krakow). It contains the code, configuration and
measurement data of a continuous-training / continuous-deployment (CT/CD) pipeline for an image classifier
(EuroSAT land-cover images) running on a Kubernetes cluster, and of the experiments that measure how the pipeline
scales its resources.

## What the project implements

- **Autoscaled inference**: the model is served by KServe on Knative and scales from zero to several replicas and
  back with the request rate.
- **On-demand training**: every retrain request becomes a message in RabbitMQ; a KEDA `ScaledJob` starts one training
  Job per message and scales back to zero when the queue is empty.
- **In-place vertical resize**: a small controller watches CPU throttling in Prometheus and grows the CPU of a running
  training pod without restarting it.
- **Closed CT/CD loop**: a monitor evaluates the served model on live traffic, requests retraining when accuracy drops
  under data drift, and promotes a new model only after a paired statistical comparison in shadow mode.
- **Model registry and observability**: MLflow stores model versions and promotion decisions; Prometheus and Grafana
  record every scaling event and latency used in the analysis.

A detailed description of the components and how they interact is in [`docs/architecture.md`](docs/architecture.md).

## Experiments

The measurements answer the following questions:

- How long is a serving cold start with and without an image pull, and what does a standing pod save?
- How long does it take from a retrain message to the first training step?
- How do predictor replicas and latency follow a changing request rate?
- Does the CT/CD loop detect drift, retrain and promote reliably, end to end?
- How does training throughput scale with CPU cores?
- Does the in-place resize controller beat static CPU sizing?

Raw results of every run are kept under `experiments/<experiment>/results/`.

## Repository layout

| Path | Contents |
|---|---|
| `cluster/` | Cluster and platform component configuration, Helm values |
| `manifests/platform/` | MLflow, RabbitMQ, Prometheus rules, ServiceMonitors and Grafana dashboards |
| `manifests/eurosat/` | The pipeline: ServingRuntime, ScaledJob, monitor, vresizer, RBAC |
| `training/` | Training Job: fine-tuning, ONNX export, MLflow registration, deployment to KServe |
| `predictor/` | KServe model server (ONNX Runtime) |
| `monitor/` | Online evaluation, promotion decision, retrain requests |
| `vresizer/` | In-place vertical CPU controller for the training pod |
| `data/` | Dataset preparation: EuroSAT test set and data blocks with seeded drift |
| `experiments/` | Experiment drivers, shared measurement tooling and raw results |
| `tests/` | Unit tests of the pipeline components and the measurement tooling |
| `versions.env` | Pinned versions and tunable parameters |

## Stack

Kubernetes 1.34 (minikube) · Knative Serving 1.20 with Kourier · KServe 0.20 · KEDA 2.20 · RabbitMQ 4.3 · MinIO ·
MLflow 3.17 · Prometheus, Alertmanager, Grafana (kube-prometheus-stack) · PyTorch 2.15 (CPU) · ONNX Runtime 1.31
