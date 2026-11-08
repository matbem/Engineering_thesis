# Version matrix

Every number here is pinned in [`versions.env`](../versions.env), which is the
only place a version is written down. The scripts in `cluster/` read it; nothing
is hard-coded in a script or a manifest.

**Last verified against upstream: 2026-09-20.**

## Host toolchain

| Tool | Installed | Minimum required | Notes |
|---|---|---|---|
| OS | Ubuntu 26.04, kernel 7.0.0-29-generic | — | |
| minikube | v1.38.1 | 1.38.1 | `docker` driver + `docker` runtime |
| kubectl | v1.34.10 | 1.34.0 | |
| Helm | v3.21.4 | 3.21.0 | OCI registry support required for the KServe charts |
| Docker | 29.7.2 | 27.0.0 | also the container runtime *inside* the node (29.2.1) |
| jq, yq, openssl, curl | — | — | used by the install and verification scripts |

`cluster/00-cluster.sh` checks all of these before it starts minikube.

## Cluster components

| Component | Pin | Why this version |
|---|---|---|
| Kubernetes | `v1.34.9` | KServe v0.20.0 requires ≥ 1.32. This is what the thesis cluster runs; bumping the minor forces a control-plane upgrade mid-experiment. |
| cert-manager | `v1.21.2` | Current patch of the installed line. KServe requires ≥ v1.15.0 and is tested at v1.17.0. |
| kube-prometheus-stack | `91.4.1` | Latest chart. Installed **first** so the ServiceMonitor/PodMonitor CRDs exist for every later component. |
| Knative Serving | `knative-v1.20.1` | **What the thesis cluster runs.** One minor below the 1.21.1 KServe v0.20.0 is tested against (provenance below); kept so that all measurements come from one version. Upgrading means re-measuring. |
| net-kourier | `knative-v1.20.0` | What the thesis cluster runs; net-kourier has its own patch numbering within the 1.20 line. Lighter than Istio; the thesis does not need a mesh. |
| KServe | `v0.20.0` | Latest release. |
| KEDA | chart `2.20.2` | Latest chart. KServe pins 2.18.0 for its own KEDA-based LLM autoscaling, which this thesis does not use — KEDA here drives the training `ScaledJob` independently. |
| MinIO | chart `5.4.0`, server `RELEASE.2024-12-18T13-15-44Z`, mc `RELEASE.2024-11-21T17-21-54Z` | Latest chart; the image tags are the chart's own defaults, pinned explicitly so the thesis can name the exact build. |
| MLflow | `v3.16.1` | Latest release. Built locally from `cluster/mlflow/Dockerfile` into minikube's docker daemon — no registry. |
| RabbitMQ cluster operator | `v2.23.0` | Latest release. |
| RabbitMQ broker | `rabbitmq:4.3.4-management` | The operator's default for v2.23.0, pinned so a later operator bump cannot change the broker mid-experiment. |

**Known drift:** `config-autoscaler` holds none of the keys `03-knative.sh` sets (`scale-to-zero-grace-period`
and friends). The Knative defaults equal the pinned values, so behaviour matches. See [`spikes.md`](spikes.md).

## Pipeline images

Built locally into minikube's docker daemon. Base image for all three:
`python:3.12.16-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30`.

| Image | Local image ID | Notes |
|---|---|---|
| `dev.local/thesis/eurosat-trainer:0.6` | `sha256:4fe69bc0d476cf9c403d89955af81a78f5413ea4d9827684f0ea9b438e0f2e48` | Same packages as 0.5. `TORCH_THREADS=auto` follows the cgroup CPU quota (in-place resize), `eurosat_train_images_total`, `SKIP_DEPLOY`, bench step timings |
| `dev.local/thesis/eurosat-trainer:0.5` | `sha256:a6b07ecd8a9a6dd32df55f13a2daf89fb15e628ef9b8f483ad0b94bec3223f1c` | torch 2.15.0+cpu, torchvision 0.29.2+cpu, onnxruntime 1.31.1, same versions as 0.4 |
| `dev.local/thesis/eurosat-predictor:0.4` | `sha256:c8c30a0e9b5506ebe601fa140de1963c9b91d59f154c146cc789d6a6e21e8d48` | Adds `confidence` to the response. Cold-start numbers are not comparable with 0.3 |
| `dev.local/thesis/eurosat-monitor:0.3` | `sha256:5d901ab6d8fe9b6f68554f9a6f509edc7755a35b07ffe0fc18f962fd9cbc89d4` | |

The predictor pins kserve, onnxruntime and numpy; its other transitive packages resolve at build time, and
minor versions moved between 0.3 and 0.4. Warm p50 for a 16-image request on 1 CPU, same model, 120
alternating requests: 0.3 943.1 ms, 0.4 939.9 ms.

### Provenance of the Knative pin

KServe ships its tested dependency versions in its own install script. For
v0.20.0:

```bash
curl -sL https://raw.githubusercontent.com/kserve/kserve/v0.20.0/hack/setup/quick-install/kserve-knative-mode-dependency-install.sh \
  | grep -E '^(KNATIVE_SERVING_VERSION|CERT_MANAGER_VERSION|KEDA_VERSION|PROMETHEUS_VERSION)='
```

```
CERT_MANAGER_VERSION=v1.17.0
KNATIVE_SERVING_VERSION=1.21.1
KEDA_VERSION=2.18.0
PROMETHEUS_VERSION=83.4.0
```

Those are minimum/tested values, not ceilings. The Knative pin sits one minor
below the tested value because it records the running cluster, on which all
experiments were made. Everything KServe only talks to through a stable API takes
the latest patch.

## Thesis parameters

These are measurement inputs, not versions, but they belong under version
control for the same reason. All live in `versions.env` and are applied by the
scripts, so a cluster rebuild reproduces them exactly.

| Parameter | Value | Set by | Effect |
|---|---|---|---|
| `PROM_SCRAPE_INTERVAL` | `10s` | `02-monitoring.sh` | Time resolution of every scaling measurement. |
| `PROM_RETENTION` | `30d` | `02-monitoring.sh` | How long experiment series are kept. |
| `KN_ENABLE_SCALE_TO_ZERO` | `true` | `03-knative.sh` | The inference-side scaling behaviour under study. |
| `KN_SCALE_TO_ZERO_GRACE_PERIOD` | `30s` | `03-knative.sh` | Directly sets the observed scale-down latency. |
| `KN_SCALE_TO_ZERO_POD_RETENTION_PERIOD` | `0s` | `03-knative.sh` | No extra hold after the grace period. |
| `KN_STABLE_WINDOW` | `60s` | `03-knative.sh` | Averaging window the autoscaler uses outside panic mode. |
| `MINIKUBE_CPUS` / `MINIKUBE_MEMORY` | `12` / `16g` | `00-cluster.sh` | Resource ceiling every scaling run competes for. |
| `autoscaling.knative.dev/target-burst-capacity` | `-1` | `compare_and_deploy.py` (ISVC annotation) | Activator always in the request path, warm and cold (`spikes.md`, 0.3). |
| `TAU` / `DELTA` | `0.85` / `0.05` | `manifests/eurosat/06-monitor.yaml` | Retrain below this live accuracy, or this far below the baseline. |
| `ALPHA` / `SLO_P95_MS` | `0.05` / `2000` | `manifests/eurosat/06-monitor.yaml` | McNemar significance level; warm p95 limit for a 16-image request. |
| `CANARY_PERCENT` | `10` | `manifests/eurosat/05-scaledjob.yaml` | Candidate's share of traffic on the plain URL; applied by the trainer's deploy step. |
| Trainer resources | `2` CPU / `4Gi`, requests = limits | `manifests/eurosat/05-scaledjob.yaml` | **Guaranteed QoS since 2026-11-07** (trainer 0.6, vertical resize). Earlier runs (X2, X4) were Burstable: requests 2 CPU / 2Gi, limits 2 CPU / 4Gi. |
| ScaledJob `rollout.strategy` | `gradual` | `manifests/eurosat/05-scaledjob.yaml` | A ScaledJob update no longer deletes running Jobs (KEDA default `immediate` does). |

### Metrics configuration (changed in Knative ≥ 1.20)

Knative reworked observability onto OpenTelemetry. The old
`metrics.backend-destination: prometheus` key **no longer does anything**, and
both new protocol keys default to `none`:

| Key | Value | Consequence if unset |
|---|---|---|
| `metrics-protocol` | `prometheus` | Control plane never opens `:9090` (`http-metrics`); the autoscaler ServiceMonitors return 503. |
| `request-metrics-protocol` | `prometheus` | The queue-proxy sidecar never opens `:9091` (`http-usermetric`); there are no per-revision request/concurrency series at all. |
| `metrics-export-interval` / `request-metrics-export-interval` | `10s` | Defaults to 60s, which is too coarse to see a 0→1→0 transition. |

Both are set by `cluster/03-knative.sh` and asserted by `cluster/99-verify.sh`.
The matching scrape targets are in `manifests/platform/monitoring/`.

## Re-verifying the pins

```bash
# Latest upstream release of each component
for r in cert-manager/cert-manager knative/serving knative-extensions/net-kourier \
         kserve/kserve kedacore/keda rabbitmq/cluster-operator mlflow/mlflow; do
  printf '%-40s %s\n' "$r" \
    "$(curl -sL "https://api.github.com/repos/$r/releases/latest" | jq -r .tag_name)"
done

# Latest chart versions
helm repo update >/dev/null
helm search repo prometheus-community/kube-prometheus-stack kedacore/keda minio/minio \
  jetstack/cert-manager --versions | head

# What KServe itself is tested against (ground truth for the Knative pin)
curl -sL "https://raw.githubusercontent.com/kserve/kserve/${KSERVE_VERSION}/hack/setup/quick-install/kserve-knative-mode-dependency-install.sh" \
  | grep -E '^[A-Z_]+_VERSION='
```

## Checking the live cluster against these pins

```bash
cluster/99-verify.sh
```

Exits non-zero and prints `expected X, got Y` for every component, ConfigMap
key and scrape target that has drifted.
