# WS0 verification spikes

Run on 2026-11-02 against the live `thesis` cluster with a throwaway InferenceService `spike` in
namespace `models` (two existing ResNet-50 candidates, `block_00` and `block_01`, plus temporary
copies for extra revisions), removed afterwards. To tell the revisions apart, requests carried 12 test
images on which the two models disagree: a tag "serves model X" only if all 12 predictions match X.

## 0.1 Tag routing under Kourier: works

ISVC annotated `serving.kserve.io/enable-tag-routing: "true"`, `canaryTrafficPercent: 10`.
`status.components.predictor.traffic`:

| tag | percent | revision | url |
|---|---|---|---|
| `latest` | 10 | `spike-predictor-00002` | `http://latest-spike-predictor.models.192.168.49.2.sslip.io` |
| `prev` | 90 | `spike-predictor-00001` | `http://prev-spike-predictor.models.192.168.49.2.sslip.io` |

Through the Kourier NodePort with the matching `Host` header:

| Host | Result |
|---|---|
| `prev-spike-predictor...` | 200, 12/12 match the `block_00` model (champion) |
| `latest-spike-predictor...` | 200, 12/12 match the `block_01` model (candidate) |
| `spike-predictor...` | 200 (subject to the traffic split) |
| `spike.models...` (top-level ISVC URL) | 404, as expected without Istio |

Path is `/v1/models/<isvc name>:predict`. Each tag is its own revision, so **shadow evaluation of a
scaled-to-zero pair costs two cold starts**, one per revision.

## 0.2 Promote / rollback semantics: all three hold

| Step | Patch | Traffic after | Check |
|---|---|---|---|
| (b) rollback | `canaryTrafficPercent: 0` | `prev` 100 → rev 1, `latest` 0 → rev 2 | plain URL serves the champion |
| (c) new candidate after rollback | new `storageUri`, canary 10 | `prev` 90 → **rev 1**, `latest` 10 → rev 3 | split is champion vs new, rejected rev 2 is gone |
| (a) promote | `canaryTrafficPercent: null` | `latest` 100 → rev 3, **no `prev` tag** | plain URL serves rev 3 |
| next candidate after promote | new `storageUri`, canary 10 | `prev` 90 → rev 3, `latest` 10 → rev 4 | split is new champion vs new |

**Decision: `rollback()` patches `canaryTrafficPercent: 0`.** No champion revision is recreated, so
rollback itself costs no cold start. `spec.predictor.model.storageUri` keeps pointing at the rejected
model until the next candidate; that is cosmetic, because traffic follows the revision, so never read
the champion from the ISVC spec: `champion.json` is the source of truth.

Consequences for `tag_urls()`:

- After a promotion the `prev-` host answers **404**, so the champion URL is the `prev` tag if it
  exists, otherwise the plain predictor URL.
- After a rollback the `latest` tag still exists at 0% and still answers, so a tag's existence does
  not mean a candidate is pending. Only `candidate.json` says that.

## 0.3 Activator in path

`target-burst-capacity` default on this cluster is `211`; `container-concurrency-target-default` 100
at 70% utilisation gives 70 per pod. With warm pods the SKS stayed in `Proxy` mode, so the activator
stays in the warm request path. Excess burst capacity is `pods × 70 − 211`, still negative at
`maxReplicas: 3` (`210`), so the default is only on the safe side by a margin of 1.

**Decision: every ISVC sets `autoscaling.knative.dev/target-burst-capacity: "-1"`** (activator always
in path). Verified: the annotation reaches the Knative revision and SKS stays `Proxy`. Warm and cold
requests then share one data path, and a change of Knative default cannot move the warm baseline.

`kubectl get pods -n models -l serving.kserve.io/inferenceservice=eurosat` selects the predictor pods
on KServe v0.20 (addendum A.1), so the driver needs no `serving.knative.dev/configuration` fallback.

## Cluster drift found on the way

- Knative on the live cluster is **1.20.1** (net-kourier **1.20.0**). `versions.env` said
  `knative-v1.21.1`; it now pins the running versions, which sit one minor below KServe's tested 1.21.1.
- `config-autoscaler` holds only `_example`: the keys `cluster/03-knative.sh` patches
  (`scale-to-zero-grace-period` and friends) are not set live. The Knative defaults happen to equal the
  pinned values (30s, 0s, 60s, enabled), so behaviour matches, but only by coincidence.

The MinIO `datasets` bucket notification (`arn:minio:sqs::thesis:amqp`, prefix `eurosat/blocks/`) was
configured by hand: nothing in the repo creates it, so a rebuilt cluster does not have it.

## Deviations from `plan-online-eval.md`

- **Keep-alive worker not implemented.** §1 locks one message = one Job and defers `IDLE_TIMEOUT_S`, while
  WS2.3, 2.5, 2.8, X2 and X3 still describe it. The locked table won: no idle loop, warm state cache or
  `warm` label. X2 has L1 and L2 only, X3 sweeps serving only. Ack-after-success and the heartbeat thread
  (WS2.3, 2.4) are kept.
- **Bench mode stops after `train`**: it deploys nothing, so repetitions leave no revisions behind.
- **The ack runs on the main thread**, which owns the connection, so `add_callback_threadsafe` is not needed.
- **`SLO_P95_MS` counts warm requests only**: a cold start depends on the autoscaler, not the model.
- **`CANARY_PERCENT` is set on the ScaledJob**, because `deploy_canary` runs in the trainer, not the monitor.
- **New lineage** `eurosat-resnet50-online`; the old one stays in MinIO.

## Calibration caveat

`experiments/x4/results/drift_calibration.csv` was measured on a champion trained on clean data, and predicted
haze correctly (82.1% at t = 0.8). The first end-to-end run then fell to 44.1% on `block_13`, against 13 pp
predicted for season. Season was not the cause: fine-tuning on one hazy block moves the model onto hazy data.
The `block_11` model scores 96.6% at haze t = 0.8 but 57.4% on clean images, and the old schedule removed the
haze at the same moment season started.

Blocks 13-17 now apply season t = 0.75 on top of haze t = 0.8. On the regenerated blocks the `block_11` model
goes from 93.0% (`block_12`) to 80.0% (`block_13`), a 13.0 pp drop (haze-adapted table:
`experiments/x4/results/drift_calibration_haze_adapted.csv`). The drop must stay below `TAU`: `block_13` is the
first block after a promotion, so it sets the baseline and the `DELTA` rule cannot fire there.

The same forgetting applies to the revert at `block_18`, which removes both drifts at once. It is not
calibrated: it needs a champion trained on the new blocks 13-17. It was 78.3% in the first run, and is
expected to be lower now.

---

# VR0 verification spikes (`plan-vertical-resize.md`)

Run on 2026-11-07 against the live `thesis` cluster (Kubernetes v1.34.9, Docker 29.2.1 via cri-dockerd,
kernel 7.0.0) with throwaway pods `vr0-resize` and `vr0-threads` in `pipeline` (label `spike=vr0`), removed
afterwards.

## VR0.1 In-place resize: works, but `status.resources` is never updated

- `kubernetes_feature_enabled{name="InPlacePodVerticalScaling",stage="BETA"} 1`; node cgroup fs is `cgroup2fs`.
- Busybox pod, `restartPolicy: Never`, `resizePolicy` NotRequired for cpu and memory, requests = limits
  cpu 1 / memory 256Mi → QoS `Guaranteed`, `cpu.max` = `100000 100000`.
- **The plan's `--type merge` patch is rejected.** A JSON merge patch replaces the whole `containers` list, so
  the memory request and limit disappear ("resource requests cannot be removed", "Pod QOS Class may not
  change"). A **strategic merge patch** (kubectl's default, `application/strategic-merge-patch+json`) merges
  by container name and works:
  `kubectl patch pod <p> --subresource resize -p '{"spec":{"containers":[{"name":"c","resources":{"requests":{"cpu":"2"},"limits":{"cpu":"2"}}}]}}'`.
  The other option is a merge patch that repeats every resource of the container.
- After the patch (API round trip 67 ms) `cpu.max` inside the container read `200000 100000` on the first
  `exec`, 10 ms after the patch returned. `docker inspect` shows `CpuQuota=200000 CpuShares=2048`.
  `allocatedResources.cpu` = 2, `restartCount` 0, `metadata.generation` = `status.observedGeneration` = 2, no
  `PodResize*` condition left over, and kubelet emits a `ResizeCompleted` event with the new resources.
- **`status.containerStatuses[0].resources` stayed at cpu 1 for the pod's whole life (> 3 min).** cri-dockerd
  does not report container resources in the CRI `ContainerStatus`, so kubelet keeps the value it had at start.
  The resize itself is enforced (cgroup, Docker config, allocated status).

✅ with one deviation: the "`status.resources` shows cpu 2" check cannot pass on this runtime. Signals to use
instead: `allocatedResources`, absence of `PodResizePending`/`PodResizeInProgress`, the `ResizeCompleted`
event and `cpu.max` as read by the trainer (VR2 `threads` log).

## VR0.2 Infeasible and deferred: both reasons observed

Node `allocatable.cpu` = **20** (the Docker driver exposes the host's cores, not `MINIKUBE_CPUS=12`); 3.3
CPU requested by other pods.

| Requested | Condition | Reason | Message |
|---|---|---|---|
| 24 | `PodResizePending` | `Infeasible` | `Node didn't have enough capacity: cpu, requested: 24000, capacity: 20000` |
| 18 | `PodResizePending` | `Deferred` | `Node didn't have enough resource: cpu, requested: 18000, used: 3300, capacity: 20000` |

In both cases `allocatedResources` and `cpu.max` stayed at 2. Patching back to 2 cleared the condition. The
`used` figure excludes the resized pod's own request.

## VR0.3 Throttling metrics: scraped every 10 s, but only per pod

- kube-prometheus-stack ServiceMonitor `monitoring-kube-prometheus-kubelet`, endpoint `/metrics/cadvisor`:
  `interval: 10s` (= `PROM_SCRAPE_INTERVAL`). No change to `cAdvisorInterval` is needed.
- The chart's metricRelabelings drop `container_cpu_cfs_throttled_seconds_total` but keep
  `container_cpu_cfs_periods_total` and `container_cpu_cfs_throttled_periods_total`.
- **No series in this cluster carries a `container` label.** cAdvisor under cri-dockerd + cgroup v2 + systemd
  sees only the pod cgroups (`id=/kubepods.slice/kubepods[-burstable]-pod<uid>.slice`). The selector
  `{namespace="pipeline",container="train"}` used in VR4 matches nothing, either now or for the past trainer
  pods (`container_cpu_usage_seconds_total{pod=~"eurosat-train.*"}` exists only with an empty `container`).
  The existing `experiments/queries/*.promql` already use `container=""` for this reason.
- Both cfs series exist per pod with `namespace` and `pod` labels (checked on `vr0-resize`). For a
  single-container Guaranteed trainer pod the pod cgroup quota equals the container limit, so the pod-level
  throttle ratio is the container's.
- PodMonitor-scraped `eurosat_train_phase` carries `namespace`, `pod`, `container="train"`, `block`, `phase`.
  The `on (namespace, pod)` join in VR4 works.

✅ series present and interval recorded, after a selector change (below).

## VR0.4 Changing torch threads at runtime: 1.54× from 2 → 4

`experiments/spikes/vr0_threads.py` in a one-off pod from `eurosat-trainer:0.5` (torch 2.15.0+cpu),
requests = limits = 4 CPU / 4Gi (`cpu.max` `400000 100000`). Same step as `train.py` on random data:

| Segment | Threads | Steps | Steps/s | Median step |
|---|---|---|---|---|
| warm-up | 2 | 5 | 0.516 | 1.89 s |
| A | 2 | 20 | 0.533 | 1.88 s |
| B | 4 | 20 | 0.821 | 1.19 s |
| C | 2 | 10 | 0.512 | 1.91 s |

Speed-up 2 → 4 threads: **1.54×** (efficiency 0.77). Switching back to 2 gives 0.96× of segment A. No crash,
no deadlock, `restartCount` 0. This is above the plan's 20% go/no-go mark, but X5 (VR1) is still the
formal check: it measures with full images and a separate pod per core count.

## VR0.5 ScaledJob has no `/scale` subresource

`kubectl get --raw /apis/keda.sh/v1alpha1 | jq -r '.resources[].name'`:
`clustertriggerauthentications(/status)`, `scaledobjects(/status)`, `scaledjobs(/status)`,
`triggerauthentications(/status)`. There is no `scaledjobs/scale` (and no `scaledobjects/scale`). This is the
evidence that VPA cannot `targetRef` the ScaledJob. Its Jobs get a new name per trigger, so they cannot be
targeted either.

## Consequences for later workstreams

- **VR4 rules**: replace `container="train"` with pod-level series, e.g.
  `container_cpu_cfs_throttled_periods_total{namespace="pipeline",pod=~"eurosat-train-.*",container=""}` (same for
  `cfs_periods_total` and `container_memory_working_set_bytes`). `kube_pod_container_resource_limits` comes from
  kube-state-metrics and does have `container="train"`; aggregate it `by (namespace, pod)` as written.
- **VR5 patch**: send `application/strategic-merge-patch+json` (or a merge patch repeating memory) to
  `pods/<p>/resize`. "Current CPU" = `allocatedResources.cpu`, never `status.resources`.
- **VR5 node_free**: compute from the 20-CPU allocatable reported by the node, not from `MINIKUBE_CPUS`. Other
  resized pods' requests must come from `allocatedResources`, because `status.resources` is stale.
- **X6 latency chain**: the "`status.resources` updated" step does not exist on cri-dockerd. Use
  `allocatedResources` → `ResizeCompleted` event → trainer `threads` log.
- **VR1 / X5**: the 8-core cap was argued from the 12-CPU Minikube setting. The node actually has 20 allocatable
  CPU, so the limit can be decided from the measured curve. Leave headroom for the stack and inference.
- **To verify in X6**: whether kube-state-metrics' `kube_pod_container_resource_requests` (used by
  `reserved_cpu_core_seconds.promql`) follows `spec` after a resize. It should, because spec is the desired
  value. That determines whether reserved core-seconds for C* conditions can use the existing query.

---

# Measurement campaign spikes (docs/plan-campaign.md CP0), 2026-11-08

## CP0.1 Knative 1.20 metric names (OpenTelemetry → Prometheus)

| What | Metric | Source / labels |
|---|---|---|
| Activator request count | `http_server_request_duration_seconds_count` | `job="activator-service"`, `kn_service_name`, `kn_revision_name`, `http_response_status_code` |
| Activator latency histogram | `http_server_request_duration_seconds_bucket` | same; buckets up to **10 s** (+Inf) |
| Queue-proxy request count | `kn_serving_invocation_duration_seconds_count` | `job="monitoring/knative-queue-proxy"`, `namespace="models"`, `pod` (**no revision label**: the pod name carries it) |
| Queue-proxy latency histogram | `kn_serving_invocation_duration_seconds_bucket` | same; buckets up to **10 s** |
| Autoscaler desired pods | `kn_revision_pods_desired` | `job="autoscaler"`, `kn_service_name`, `kn_revision_name`, `k8s_namespace_name` |
| Autoscaler actual pods | `kn_revision_pods_count` | same (also `_not_ready_count`, `_pending_count`, `_terminating_count`) |
| Autoscaler requested pods | `kn_revision_pods_requested` | same |
| Panic mode | `kn_revision_panic_mode` | same (also `kn_revision_concurrency_{stable,panic,target}`) |

Both latency histograms top out at 10 s: a p95 above 10 s (E3b saturation, a cold start during a drain) is
reported as 10 s by `histogram_quantile`. Client-side latency (`samples.csv`) is the measurement; Grafana only
illustrates. The old names (`activator_request_count`, `revision_app_request_latencies`, …) do not exist.

## CP0.2 Window 6s: W is ~4.5 s, not ~36 s

The ISVC was in a broken state before the campaign (`spec.storageUri` = `s3://models/spike-broken/serve` from
the WS0 broken-artifact test, `canaryTrafficPercent: 0`, `Ready=False`). `run_x.py serving-config
--storage-uri …/block_18-1793650936/serve` (the last champion of the X4 pilot) repaired it and applied
`target 1`, `window 6s`, `maxReplicas 3` in one patch → revision `eurosat-predictor-00019`;
`kubectl get revision` shows `autoscaling.knative.dev/target: "1"`, `window: 6s`, `max-scale: "3"`.

`run_x.py measure-w --reps 3` (`experiments/x3a/results/w-20261108-182033`, `w-20261108-184623`), last response →:

| Window | pod gets `deletionTimestamp` (stops serving) | pod object deleted |
|---|---|---|
| 6s | 3.16 / 4.52 / 4.72 s (median **4.5 s**) | 38.4 / 39.5 / 38.5 s |
| 60s | 59.0 / 57.6 / 57.3 s (median **57.5 s**) | 92.1 / 92.9 / 92.0 s |

- W ≈ stable window − 1…2 s (the window counts from the request start). The 30 s
  `scale-to-zero-grace-period` is **not** part of W: with `target-burst-capacity: -1` the activator is always in
  the path, so the autoscaler removes the last pod as soon as the window says 0, and the ~30 s after that is
  only the pod's drain (`Terminating`, kubelet `Ready` still true until ~25 s later).
- A terminating pod receives no requests. Check: request, wait 10 s, request again → the second request
  started **two new pods** and took **25.5 s** (a cold start from zero pods takes ~4.4–5.2 s). With a 2 s gap
  the second request was warm (986 ms) and no pod was created. Cause of the 25 s not investigated; a cold start
  that overlaps the old pod's drain is much slower than one from zero pods. It will show up in E3a/E3b.
- Consequence: the plan's `--w-s` "~36" would be wrong by 8×. `versions.env` now holds `E3A_W_S=4.5`,
  `E3A_W_CONTROL_S=57.5`; `campaign.sh` passes them to `x3a`. podwatch logs `terminating` and `not_ready`, and
  the cold flag (`loadgen.cold_flags`) treats a pod as serving from `ready` to its first
  `terminating`/`not_ready`/`deleted`.
- **One cold request starts two pods.** `target 1` × default `target-utilization-percentage` 70 → per-pod target
  0.7 → ⌈1 / 0.7⌉ = 2. This is the 0.7 in the plan's N(λ) formula. Reserved resources of a cold start are
  therefore 2 × 0.525 CPU.

## CP0.3 Scale-out with target 1: 3 pods in 15 s

`loadgen.py --rate 2.5 --duration-s 180` from zero pods (podwatch alongside): pods Ready at +3.2, +3.3 and
**+15.2 s** after the first request; 443 requests, all 200; achieved 2.460 req/s (target 2.5, −1.6%); client
latency p50 2.66 s, p95 8.86 s, max 13.4 s (3 CPU-limited pods ≈ saturation). Send lag behind schedule:
p50 1 ms, max 3 ms. The KS test of that one profile gave p = 0.006; the generator itself is calibrated: over
400 seeds of the same profile 6.2% of tests reject at α = 0.05, and the p-values are uniform (KS p = 0.20). Seed 0
of this particular profile is an unlucky draw, not a generator bug.

## CP0.4 Memory: the minikube container limit (16 GiB) is the ceiling, not node allocatable

`kubectl describe node`: allocatable memory 27 983 852 Ki (26.7 GiB) is the **host's** memory (docker driver), as
for CPU. The real limit is the minikube container's cgroup: `docker stats thesis` → 4.47 GiB / **16 GiB** with the
idle stack. Campaign peak: stack 4.5 + 3 predictor pods 1.7 + trainer 5 = 11.2 GiB → **4.8 GiB headroom** (≥ 2 GiB
✅). `campaign.sh` preflight checks this from `docker stats`. The host itself had 5.2 GiB of swap in use: close
other applications before measuring (preflight warns when swap is in use).
(`kubectl top` does not work: the metrics-server addon's API is unavailable. Not needed.)

## CP0.5 kube-state-metrics follows an in-place resize within one scrape

Throw-away pod `spike-ksm-resize` (container `train`, 1 CPU Guaranteed), resized to 2 via `pods/<p>/resize`:
`kube_pod_container_resource_limits{container="train",resource="cpu"}` and `…_requests` showed 2 after
**10.2 s** (one scrape). The CPU-limit-change annotation (pipeline dashboard) uses
`changes(kube_pod_container_resource_limits{namespace="pipeline",container="train",resource="cpu"}[20s]) > 0`, and the
reserved core·s queries are valid for resized pods.

**Found on the way:** kube-state-metrics also exports `kube_pod_container_resource_requests` for **Completed**
pods (11 series for 11 trainer pods, 10 of them finished, kept by `successfulJobsHistoryLimit`).
`experiments/queries/reserved_*_seconds.promql` summed them, i.e. a finished training pod counted as reserved for
as long as it stayed in the Job history. Both queries now multiply by `kube_pod_status_phase{phase=~"Pending|Running"}`
(completed trainers → 0). The X4 pilot's `resources.csv` was computed with the old query (the pilot is dropped).

## CP2–CP9 checks done during preparation

- Trainer `0.7` / monitor `0.4` built and rolled out; ScaledJob memory 5Gi (Guaranteed). vresizer runs
  `VRESIZE_MODE=step`, `CPU_MAX=4` (the live Deployment still had `CPU_MAX=8` from before VR1 until `dev-env.sh` re-applied it).
- E2 warm pod (`x2 --level WARMPOD --reps 2`): exec → train start 3.18 / 2.56 s (imports 2.6 / 2.1 s), no KEDA Job
  created, pod deleted at the end. `BLOCK_KEY` already existed in `train.py`; `METRICS_LINGER_SECONDS=0` in the warm pod.
- `x1 --levels L2,L3 --reps 1`: L2 cold 5.22 s (phases.py: init_prepare 1.63, storage-initializer 1.02,
  container_prepare 1.03, model load 0.41, ready→response 1.07 s), warm 0.97 s; L3 toggles minReplicas (2 revisions per rep).
- `x3b --runs 1 --hold-s 20 --levels 0.5,2` reached 3 Ready pods and returned to 0 (39 s after the last response).
  `x3a --lw 4 --n 1 --control-point 1`: window switched to 60s and back to 6s.
- `l1_image.sh setup` now also points the ServingRuntime and the ScaledJob at `localhost:5000/…` (same image IDs,
  `IfNotPresent`); `teardown` points them back. Checked setup → teardown (no evict); without this, `evict` would have
  left `dev.local` references that cannot be pulled (ImagePullBackOff).
- `phases.py` on a copy of the X4 directory: no negative phase; `runtime_start` was negative in 4 of 4 training starts
  and is merged into `imports` (`runtime_merged=1`).
- Grafana: four dashboards with fixed uids/panel ids load; `capture.py --check` runs every panel query without error.
  `capture.py --run-dir w-20261108-182033` rendered 5 PNGs (renderer 0 → 1 → 0) + CSVs. `capture.py --snapshot`:
  1.1 GB; a local `quay.io/prometheus/prometheus:v3.14.0-distroless` on the snapshot answered a query for that run.
  `kubectl cp` cannot work (distroless image, no tar): the snapshot is read from the PVC hostPath through `docker exec thesis`.
- Not run here (left for the rehearsal `campaign.sh day1|day2 --dry`): CP6 vresizer full-Job acceptance, E7/E8 Jobs,
  E5 two-seed dry run, L1 with evict.

---

# MLflow registry spikes (`docs/plan-mlflow-registry.md` ML0)

Run on 2026-11-14 against the live `thesis` cluster from a throwaway pod `mlflow-spike` (trainer image `0.7`,
`mlflow-skinny==3.17.2`, `minio-creds` + `MLFLOW_S3_ENDPOINT_URL`). Leftovers kept as evidence: experiment
`spike-registry` (id 7, one run), registered model `eurosat-spike` (v1, alias `champion`).

## ML0.1 Server flags: direct S3 artifacts work

Server upgraded to `v3.17.2` (one version for server and clients, see ML8) with `--default-artifact-root=s3://mlflow
--no-serve-artifacts`. The 3.16 → 3.17 upgrade carries one schema migration (`b7e2c1a4d9f3` → `75868b020152`), so
`mlflow.yaml` got an initContainer `mlflow db upgrade` (a no-op when the schema is current). The 7 old experiments
and their runs are still listed (22 runs in `eurosat-resnet50`; they keep `mlflow-artifacts:/N`). A new experiment
gets `s3://mlflow/7`; `log_artifact(model.onnx, "serve")` lands at `mlflow/7/<run>/artifacts/serve/model.onnx`
written by the client's boto3 (`run.info.artifact_uri` = `s3://mlflow/7/<run>/artifacts`); the server does not
proxy (no artifact routes are served with `--no-serve-artifacts`).

## ML0.2 Registry API: works; the two "not found" codes differ

`create_model_version(name, source="s3://mlflow/7/<run>/artifacts/serve", run_id, tags, await_creation_for=0)`
→ v1, status `READY`, `mv.source` is the unchanged `s3://` URI. Set / read / delete alias work.

| Case | Exception | `error_code` | HTTP | Message |
|---|---|---|---|---|
| (a) alias missing on an existing model | `RestException` | `INVALID_PARAMETER_VALUE` | 400 | `Registered model alias champion not found.` |
| (b) registered model missing (`get_model_version_by_alias`, `get_registered_model`) | `RestException` | `RESOURCE_DOES_NOT_EXIST` | 404 | `Registered Model with name=… not found` |
| server unreachable | `MlflowException` | `INTERNAL_ERROR` | – | `API request to … failed` |

(a) uses a generic code, so `registry.py` maps it to `None` only together with the message
`Registered model alias <alias> not found`; any other `INVALID_PARAMETER_VALUE` propagates. Other facts used by the
code: `delete_registered_model_alias` on a missing alias does not raise (clearing the candidate is idempotent);
`create_registered_model` on an existing name raises `RESOURCE_ALREADY_EXISTS`; `search_model_versions` returns
`aliases=[]` for every version, only `get_model_version*` / `get_registered_model` fill them.

## ML0.3 KServe pulls from the MLflow bucket: works

The block_18 `model.onnx` copied into the spike run's `serve/`, then `run_x.py serving-config --storage-uri
s3://mlflow/7/<run>/artifacts/serve`: revision `eurosat-predictor-00142` Ready, storage-initializer
"Successfully copied … in 1.06 s", `/mnt/models` contains exactly `model.onnx`, predict → 200. SA `kserve-minio`
needed no change.

## ML0.4 Rename: works

`rename_registered_model("eurosat-spike0", "eurosat-spike")`: version 1, its tags (incl. `decision.p`) and alias
`champion` follow the new name. The old name can be created again and starts at version 1, without aliases.

## ML0.5 Cost on the measured path, `log_input` in skinny

Trainer image, 5 reps, page cache dropped before each (`minikube ssh` → `drop_caches`; docker driver = host kernel):

| | median | range |
|---|---|---|
| `import mlflow` after the trainer's own imports (torch, torchvision, onnxruntime, boto3, pika, kubernetes) | 0.62 s | 0.59–0.64 s |
| `import mlflow` alone | 0.85 s | 0.83–0.97 s |
| first `get_model_version_by_alias` in a fresh process (in-cluster) | 15 ms | 13–92 ms |

Warm-cache reps were not faster (0.9–1.4 s, noisier): the cost is CPU (module execution), not disk. In measure-v1 the
trainer imported mlflow lazily after `deploy`, so it was outside every measured phase; from measure-v2 it is part of
the `imports` phase of every Job (bench and full).

`mlflow.data.from_numpy` does not exist in skinny (`mlflow.data.numpy_dataset` needs pandas). The entity API works
without pandas: `MlflowClient().log_inputs(run_id, [DatasetInput(Dataset(name, digest, source_type="s3",
source='{"uri": …}', profile='{"num_rows": …}'), tags=[InputTag("mlflow.data.context", "training")])])`. The trainer
uses that instead of falling back to tags.

## ML0.6 Monitor memory

`metrics-server` is not running on the cluster (`v1beta1.metrics.k8s.io` missing, cluster drift), so measured
from the cgroup instead: monitor `0.4` `memory.peak` 121 MiB (process VmHWM 93 MiB). Importing mlflow + one registry
call adds 36 MiB RSS (77 → 113 MiB for the monitor's import set). New limit 512Mi (request 192Mi); re-checked on the
`0.5` image in ML4.

## ML0.7 SQLite backup: works

`sqlite3.Connection.backup` inside the pod, then `kubectl exec … cat` → 1.0 MB copy that opens locally (7 experiments,
37 runs, alembic `b7e2c1a4d9f3`). Taken before the upgrade: `experiments/snapshots/pre-mlflow-registry/mlflow.db`.

## Cluster drift found on the way (not fixed, outside this plan)

`99-verify.sh` fails on: cert-manager v1.21.1 installed (pin v1.21.2); `config-autoscaler` has no explicit
`enable-scale-to-zero` / `scale-to-zero-grace-period` / `stable-window` keys (only `_example`; the effective defaults
equal the pinned values); the metrics-server addon is missing.

## ML3 / ML7 Acceptance on the cluster (2026-11-14)

Trainer `0.8`, monitor `0.5`, MLflow `v3.17.2`. The host was swapping (7 of 8 GiB swap in use) during all of it:
train phases took ~1100 s and evaluate ~350–390 s, ~3× the measure-v1 Jobs (block_18: 381 s / 112 s). The
evaluate phase makes no MLflow call, so this is host memory pressure, not MLflow. Close other applications before
the campaign (the runbook's swap warning). The MLflow-touching phases of a full Job: load_data 0.9–2.1 s (data +
champion lookup + run start), upload 0.8–0.9 s (two artifacts to S3 + version), deploy 0.44–0.5 s (ISVC patch + alias).

- **ML3 full Job** (block_00, empty registry): run FINISHED in `eurosat-training` with params, the block as dataset
  input, `train_loss`/`train_accuracy` per epoch, `static_test_accuracy`, `phase_*_s`, `imports_s`; artifacts
  `serve/model.onnx`, `train/state_dict.pt`; `eurosat` v1 `status=bootstrap`, alias `champion`; ISVC Ready on
  `s3://mlflow/8/<run>/artifacts/serve`. **Bench Job** (`BENCH_MAX_STEPS=1`, block_01): load_data 0.5 s incl. loading
  the champion through the registry; no run, no version.
- **ML7.1 loop** (`reset_pipeline.py`, then `driver.py --blocks 0-5`): blocks 0–5 are all `clean`, so the monitor
  never retrained by itself; three candidates were forced with retrain messages (block_01, _02, _03). Decisions:
  v2 on block_02 (b=54, c=24, p=0.0009) and v3 on block_03 (b=46, c=19, p=0.0011) better but rejected by the SLO
  (candidate p95 2769 / 2916 ms > 2000 ms, slow host); v4 on block_05 rejected as not significant (p=0.11, SLO
  temporarily 5000 ms for that block, reverted). `eurosat-decisions` matches the driver's `decisions.jsonl` one to
  one; every candidate has `parent_version=1`, `status=rejected` and its `decision.*` tags. **Promotion was not
  observed on the cluster** (unit-tested; the ISVC patch is the unchanged measure-v1 code).
- **ML7.2** rollback then a new candidate: after v2's rollback (`canaryTrafficPercent: 0`) v3's split was
  `prev` = revision 00144 = v1's `storage_uri`, `latest` = v3: the canary splits against the champion version.
- **ML7.3** outage (`scale deploy/mlflow --replicas=0`, retrain for block_00): `/targets` → HTTP 500 (not
  `no_champion`); Job failed 39 s after start (`MlflowException` on the champion alias), redelivered Job failed too,
  alias and ISVC unchanged. After scaling back to 1 the next Job succeeded. Note: a host `kubectl port-forward
  svc/mlflow` dies with the pod; re-source `dev-env.sh`.
- **ML7.4** redelivery after deploy, done deterministically: the redelivered block_00 message hit
  `method.redelivered and already_deployed()` ("redelivered but already deployed, acking", Job 15 s), no
  retraining, no new version. (Killing the pod between deploy and ack is a ~1 s window.)
- **ML7.5** `pytest`: 109 passed. `ruff`: no new findings in the changed files (the repo was not clean before).
- **ML5** `campaign.sh day2 --dry`: preflight passed with the new MLflow `/health` and `deploy/mlflow` gates; the
  `snapshot` step wrote `<snapshot>-mlflow.db` (1.2 MB) next to the TSDB snapshot. The first try found a bug
  (`reset_pipeline.py` used `DeleteObjects`, which MinIO 2024-12 rejects with `MissingContentMD5` because boto3 1.43
  sends CRC32; fixed: one `delete_object` per key). The retry failed outside this plan: the driver's default
  `--quiescence-timeout-s 900` expired while the seed-0 bootstrap Job was still training (~25 min on the swapping
  host, ~11 min normally). The rest was checked directly on real lineages: `reset_pipeline.py --archive DIR --name
  eurosat-x4-seed0-…` wrote `versions.json`, `training_runs.csv`, `decisions.csv` (3 decision runs for the ML7
  lineage, none for seed 0), `monitor_state.json` and renamed the model; `eurosat` was recreated at v1 by the next
  bootstrap (after ML3 and after ML7.3). **Re-run `campaign.sh day2 --dry` on a host without swap pressure.**
