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

`experiments/results/drift_calibration.csv` was measured on a champion trained on clean data, and predicted
haze correctly (82.1% at t = 0.8). The first end-to-end run then fell to 44.1% on `block_13`, against 13 pp
predicted for season. Season was not the cause: fine-tuning on one hazy block moves the model onto hazy data.
The `block_11` model scores 96.6% at haze t = 0.8 but 57.4% on clean images, and the old schedule removed the
haze at the same moment season started.

Blocks 13-17 now apply season t = 0.75 on top of haze t = 0.8. On the regenerated blocks the `block_11` model
goes from 93.0% (`block_12`) to 80.0% (`block_13`), a 13.0 pp drop (haze-adapted table:
`experiments/results/drift_calibration_haze_adapted.csv`). The drop must stay below `TAU`: `block_13` is the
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
