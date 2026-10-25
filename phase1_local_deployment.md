# Phase 1 — Local deployment of the CT/CD scaling pipeline

> **How to use this file:** Upload it to a new Claude chat and say "walk me through this plan step by step". Work through one step at a time, verifying each checkpoint before moving on. Exact tool versions change — before installing any component, verify the current stable version and install command against the official docs (Claude should web-search them).

## 0. Context (read first)

- **Thesis:** *Scaling of Kubernetes Cluster Resources for CT/CD Pipelines for Machine Learning* (AGH, eng. thesis, written in English). The research object is **cluster scaling behavior** (KEDA 0→1→0 for training, KServe/Knative scale-to-zero for inference), not model quality. The ML model is a small workload generator.
- **Reference work:** Luo (2023), University of Helsinki, "CTCD-e MLOps pipeline". We reuse the skeleton but **cut**: Joiner, Monitor, Knative-eventing chain, Prometheus-alert retraining trigger, Retraining-Triggering Webhook, Iter8 A/B testing. Retraining is triggered by **data arrival**, not performance degradation.
- **Supervisor decisions (binding):** no ConfigMgmt/CM topic, CT/CD suffices; do not combine two scaling methods; VPA is vertical and cannot scale to 0; KEDA does 0→1→0 (0→2→0 parallelism is a bonus); no distributed learning, no Ray, no splitting one training across pods; no big generated data stream — the driver appends **blocks of the same dataset**; KServe + KEDA together is fine.
- **Approved pipeline shape:** python script adds data block to bucket → infrastructure (KEDA trigger) → retraining → comparison of results → deploy better model to KServe.
- **Model (pending final confirmation with supervisor):** transfer learning on a small CNN — pretrained MobileNetV3-Small or ResNet18, fine-tune only the classifier head on CPU. Dataset: GTSRB or CIFAR-100. Each **data block = one new class** (or a chunk of samples). Comparison step checks accuracy on new AND old classes (catastrophic-forgetting check is optional bonus).

## 1. Prerequisites

- Machine: ideally 16 GB RAM / 6+ CPU cores free for the cluster; 30+ GB disk. If tighter, note it — component choices below (k3d, Kourier instead of Istio) are already the lean path, but resource requests may need trimming.
- Installed tools: `docker`, `kubectl`, `helm`, `k3d` (fallback: `minikube` with `--driver=docker`), `python3.11+`, `git`.
- A Git repo created from day one (e.g. `ctcd-scaling-thesis`) — everything below is committed as code so Phase 3 (cloud) is a kubeconfig switch.

**Suggested repo layout:**

```
ctcd-scaling-thesis/
├── cluster/            # k3d config, install scripts per component
├── manifests/          # KEDA ScaledJob, KServe InferenceService, RBAC, secrets templates
├── training/           # train.py, compare_and_deploy.py, Dockerfile
├── driver/             # driver.py (upload block + publish trigger message)
├── data/               # dataset prep scripts, block definitions
├── experiments/        # Phase 2: measurement scripts, results CSVs
└── docs/               # notes that become thesis chapters
```

## 2. Create the cluster

- Create a k3d cluster with an internal registry (so training images don't need a public registry):
  `k3d cluster create thesis --agents 2 --registry-create thesis-registry:5000 --api-port 6550 -p "8080:80@loadbalancer"`
- Verify: `kubectl get nodes` shows 1 server + 2 agents Ready.
- Decide namespaces up front: `pipeline` (MinIO, MLflow, RabbitMQ, jobs), `models` (KServe InferenceServices), `monitoring`, plus the namespaces the operators create (`keda`, `knative-serving`, `kserve`).

**Checkpoint:** cluster Ready, `kubectl config current-context` points at it.

## 3. Install Knative Serving + Kourier (needed for KServe scale-to-zero)

- Install Knative Serving CRDs + core (official YAMLs from the Knative release page — verify current version).
- Install **Kourier** as the networking layer (much lighter than Istio) and patch `config-network` to use it.
- Configure Magic DNS (`sslip.io`) job or set `config-domain` manually for local use.
- Key Knative settings for the thesis (in `config-autoscaler` ConfigMap): `enable-scale-to-zero: "true"` (default), note `scale-to-zero-grace-period` (default 30s) — this value directly affects the scale-down measurements in Phase 2, record whatever you set.

**Checkpoint:** all pods in `knative-serving` Running; a hello-world Knative Service scales to zero after idle and serves again on request.

## 4. Install KServe (serverless mode)

- Install KServe via its official quick-install script or manifests (verify version compatibility matrix KServe ↔ Knative ↔ Kubernetes).
- Ensure `deploymentMode` is `Serverless` (default when Knative is present).
- Smoke test: deploy the sklearn-iris sample InferenceService, curl it through the Kourier gateway, confirm prediction returns, then watch pods scale to zero after the grace period.

**Checkpoint:** sample InferenceService responds and scales 0→1→0.

## 5. Install KEDA

- `helm repo add kedacore https://kedacore.github.io/charts && helm install keda kedacore/keda -n keda --create-namespace`
- Note KEDA version — the `ScaledJob` API fields (`maxReplicaCount`, `pollingInterval`, `scalingStrategy`) go into the thesis text.

**Checkpoint:** `keda-operator` and `keda-metrics-apiserver` Running.

## 6. Install MinIO

- Helm chart (bitnami or minio official) into `pipeline` namespace, single-node, with a PersistentVolume.
- Create buckets: `datasets` (data blocks), `mlflow` (artifacts/model registry), `reports` (optional, comparison outputs).
- Store credentials as a Kubernetes Secret (`minio-creds`) — referenced by training jobs, MLflow, and KServe storage initializer.
- Port-forward the console for manual inspection: `kubectl port-forward svc/minio 9001`.

**Checkpoint:** can upload/download a test file via `mc` or the console.

## 7. Install MLflow

- Simplest local setup: a small Deployment running `mlflow server` with `--backend-store-uri sqlite:////data/mlflow.db` (PVC-backed) and `--default-artifact-root s3://mlflow/` pointing at MinIO (set `MLFLOW_S3_ENDPOINT_URL`, AWS-style creds from the secret).
- Expose via ClusterIP + port-forward for the UI.
- (Postgres backend is the cloud-phase upgrade; SQLite is fine locally and one less component.)

**Checkpoint:** MLflow UI reachable; a test run logged from a local python shell appears with an artifact stored in MinIO.

## 8. Install RabbitMQ (the KEDA trigger source)

- Helm chart (bitnami) into `pipeline`; one queue, e.g. `retraining-requests`.
- Rationale to note for the thesis: MinIO bucket notifications alone are not directly consumable by KEDA's scalers in a clean way; a message queue gives an exact, countable unit of pending work — queue length N ⇒ N training jobs, which is precisely the 0→N→0 experiment lever.

**Checkpoint:** can publish/consume a message with a throwaway python `pika` script.

## 9. Install kube-prometheus-stack

- `helm install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace`
- This is the thesis instrumentation. Confirm scraping of: kubelet/cAdvisor (per-pod CPU/RAM), kube-state-metrics (pod phases + timestamps), KEDA metrics, Knative autoscaler metrics.
- Keep default Grafana; dashboards get built in Phase 2.

**Checkpoint:** Grafana up; you can plot CPU of any pod in namespace `pipeline`.

## 10. Prepare the dataset and data blocks

- Download GTSRB (or CIFAR-100). Write `data/make_blocks.py` that splits it into **blocks**: `block_00` = initial N classes (base training set), `block_01..k` = one new class each (supervisor's transfer-learning scenario), plus a fixed held-out test set covering all classes.
- Upload `block_00` and the test set to `s3://datasets/`.
- Keep blocks small enough that one retraining ≈ 3–10 min on CPU — long enough to measure scaling, short enough to run 20+ repetitions in Phase 2.

**Checkpoint:** blocks visible in MinIO, sizes/class counts documented in `docs/`.

## 11. Build the training container

`training/train.py` — single entrypoint that:
1. Reads config from env vars (block URI, model name, MLflow URI, MinIO endpoint).
2. Downloads the accumulated training data (all blocks uploaded so far) + test set from MinIO.
3. Loads pretrained backbone (torchvision), freezes it, trains the classifier head.
4. Evaluates on the full test set; logs params + metrics (overall accuracy, per-old-classes accuracy, per-new-class accuracy) and the model artifact to MLflow (`mlflow.pytorch.log_model`, registered model name e.g. `sign-classifier`).

`training/compare_and_deploy.py` (called at the end of train.py, or a second step):
1. Reads the currently deployed model version's metrics from MLflow.
2. If new accuracy > old accuracy (define the exact rule and freeze it — it goes in the thesis), transitions the new version to Production in the MLflow registry and creates/patches the KServe `InferenceService` (kserve SDK or `kubectl apply` of a templated YAML) with `storageUri` pointing at the new artifact in MinIO.
3. If not better: log the decision, do nothing.

`training/Dockerfile`: python slim base, torch CPU wheels, mlflow, boto3, kserve. Build and push to the k3d registry: `docker build -t thesis-registry:5000/trainer:v1 . && docker push ...`

**Checkpoint:** running the container once manually as a plain Kubernetes Job completes end-to-end: model trained → logged in MLflow → InferenceService serving it → prediction via curl.

## 12. Wire KEDA — the ScaledJob

`manifests/scaledjob.yaml` (adjust to current KEDA API):

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledJob
metadata:
  name: retraining-job
  namespace: pipeline
spec:
  jobTargetRef:
    template:
      spec:
        containers:
          - name: trainer
            image: thesis-registry:5000/trainer:v1
            envFrom: [{ secretRef: { name: minio-creds } }]
        restartPolicy: Never
  pollingInterval: 5          # seconds — record this, it bounds activation latency
  maxReplicaCount: 2          # enables the 0→2→0 experiment
  successfulJobsHistoryLimit: 20
  triggers:
    - type: rabbitmq
      metadata:
        queueName: retraining-requests
        mode: QueueLength
        value: "1"            # 1 message = 1 job
      authenticationRef:
        name: rabbitmq-auth
```

- The trainer must **consume its message** (or the driver uses one-message-per-job semantics) so the queue drains and replicas return to 0. Simplest: trainer pops one message at startup; message body = block URI.

**Checkpoint:** publish one message → training pod appears within seconds → job completes → pods back to 0.

## 13. The driver script

`driver/driver.py`:
1. `python driver.py --block block_01` uploads the block to `s3://datasets/` and publishes one message (body: block URI) to `retraining-requests`.
2. `--blocks block_02 block_03` uploads both and publishes two messages (Phase 2 parallelism experiment).
3. Prints a timestamped log line at publish time — this timestamp is t₀ for all latency measurements.

## 14. End-to-end milestone (Definition of Done for Phase 1)

From zero running training pods and (optionally) zero inference pods:

1. `python driver.py --block block_01`
2. Without touching kubectl: KEDA spawns the job → training runs → MLflow shows a new run + registered version → comparison deploys the winner → KServe serves it.
3. `curl` the InferenceService → correct prediction for a new-class image.
4. After idle: training replicas 0, inference pods 0 (scale-to-zero).
5. Repeat with `block_02` — a second version appears and wins/loses per the rule.
6. Everything above is reproducible from the repo with a documented `make deploy-all` / install script.

## Troubleshooting notes (common traps)

- **KServe storage initializer can't reach MinIO** → check the `serviceaccount`/secret annotation format required by KServe for S3 creds, and use the in-cluster MinIO endpoint with `S3_USE_HTTPS=0`-style flags.
- **Knative pods Pending** → resource requests too big for the laptop; lower requests in `config-deployment` / component HPAs.
- **ScaledJob never fires** → check `kubectl get scaledjob -n pipeline -o yaml` conditions and the KEDA operator log; usually the RabbitMQ `TriggerAuthentication` host string.
- **Image pull errors in k3d** → use the registry name exactly as k3d registers it (`k3d-thesis-registry:5000` from inside the cluster).
- **Cold-start curl fails** → Kourier gateway host header must match the InferenceService URL (`kubectl get isvc` shows it).
