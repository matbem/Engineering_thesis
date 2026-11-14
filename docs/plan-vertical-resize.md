# Plan: threshold-driven in-place vertical resize of the training pod (KEDA 0→1→0 + vertical)

Implementation plan for Claude Code. Repo: `~/Enigneering_thesis`. Read this whole file and
`docs/plan-online-eval.md` §0–§2 before starting. Work through the workstreams in order (VR0 → VR8).
Each task lists files, what to change and an acceptance check (✅). Do not start a later workstream until
the previous one's checks pass. Record spike results in `docs/spikes.md`, versions in `versions.env` +
`docs/versions.md`, as for the earlier plans.

## 0. Context

Training today: KEDA ScaledJob `eurosat-train` (one message → one Job → one pod → exit, `maxReplicaCount: 1`),
ResNet-50 fine-tuning on CPU, `requests {cpu: 2, memory: 2Gi}`, `limits {cpu: 2, memory: 4Gi}`,
`torch.set_num_threads(TORCH_THREADS=2)` fixed once at startup. A full Job is ~11 min on 2 CPUs.

Supervisor (Lasoń) proposed a hybrid: KEDA keeps 0→1→0 (number of Jobs), and the training pod is scaled
**vertically**. Mateusz's constraint: **in-place only**, so training progress is never lost.

Goal of this plan: a controller that grows the CPU of the *running* trainer pod via the `/resize`
subresource when Prometheus shows it is CPU-starved **and** the previous step actually helped, plus the
experiments that quantify speed-up vs. reserved resources.

Research question added by this plan:
> Does threshold-driven in-place vertical scaling shorten event-driven CT training Jobs, at what cost in
> reserved core-seconds, and how does it compare with static sizing (current, maximum, VPA-formula)?

## 1. Decisions (locked)

| Topic | Decision |
|---|---|
| Mechanism | Core K8s in-place resize (`PATCH pods/<p>/resize`, KEP-1287, beta and on by default in 1.34). **No VPA in an active mode** (Initial/Recreate/InPlaceOrRecreate) |
| Trigger | Prometheus rule → **Alertmanager** → webhook service `vresizer` (mirrors Luo 2023: Prometheus alerts → Flask webhook). Rule = **CPU saturation** (usage / limit > 0.9), not CFS throttling: with `TORCH_THREADS=auto` the trainer is rarely throttled (spikes VR4) |
| Resized resource | **CPU only, up only, integer cores**. Memory is sized correctly at creation (4Gi) and never resized; the memory rule is a warning signal only (reactive memory cannot beat the OOM killer) |
| CPU usage in the process | `train.py` re-reads the cgroup CPU quota every N batches and calls `torch.set_num_threads()`. Without this a resize has no effect |
| Stop condition | **Hill climbing on throughput**: the next step is taken only if the previous one raised images/s by ≥ `MIN_GAIN` (10%). Plus caps: `CPU_MAX`, node free allocatable minus inference headroom |
| When | Only during the `train` phase (`eurosat_train_phase{phase="train"} == 1`) |
| QoS | Trainer becomes **Guaranteed** (requests = limits for CPU and memory); every resize patches requests and limits together |
| Baseline "VPA" | VPA's formula reproduced from Prometheus history (`experiments/x7/vpa_baseline.py`), not an installed VPA object (ScaledJob creates a new Job name per trigger → no stable `targetRef`) |
| Opt-in | Controller only touches pods with label `thesis.agh/vresize: "on"` → static conditions = remove the label |

Superseded / do NOT implement: upstream VPA in any active mode; `InPlaceOrRecreate` (its eviction fallback
kills a `restartPolicy: Never`, `backoffLimit: 0` Job); memory resize during a run; resize during
`load_data`/`evaluate`/`export`/`upload`/`deploy`; `num_workers` changes (there is no DataLoader).

## 2. Constraints

- Amends `docs/plan-online-eval.md` §2 ("No VPA"): in-place vertical resize of the training pod is now in
  scope as the supervisor's hybrid. Framing for the thesis: **KEDA controls the number of Jobs, vresizer
  controls resources inside one pod; different dimensions of the same workload.** Still open: Mateusz
  confirms this framing with Lasoń. Implementation may proceed; do not change thesis text until confirmed.
- Everything else from plan-online-eval §2 stays: no distributed training, `maxReplicaCount: 1`, pinned digests.
- Knative/KServe objects are never touched by vresizer.
- **KEDA gotcha:** with the default `rollout.strategy`, updating the ScaledJob **terminates running Jobs**.
  Experiment scripts that patch the ScaledJob between conditions must wait until no Job is running
  (or set `rollout: {strategy: gradual}` in `05-scaledjob.yaml`; decide in VR3 and note it in the thesis).

---

## VR0: Verification spikes (do first, results in `docs/spikes.md`)

0.1 **In-place resize works on the Minikube cluster.** `kubectl get --raw /metrics | grep InPlacePodVerticalScaling`
(or check kubelet/apiserver feature gates) and `minikube -p thesis ssh -- stat -fc %T /sys/fs/cgroup`
(expect `cgroup2fs`). Create a throwaway pod (`restartPolicy: Never`, `resizePolicy` NotRequired for cpu
and memory, requests = limits cpu 1, memory 256Mi), then
`kubectl patch pod <p> --subresource resize -p '{"spec":{"containers":[{"name":"c","resources":{"requests":{"cpu":"2"},"limits":{"cpu":"2"}}}]}}'`.
(strategic merge, kubectl's default: a `--type merge` patch replaces the containers list and drops memory, see spikes VR0.1).
✅ `status.containerStatuses[0].allocatedResources` shows cpu 2 (`status.resources` is never updated under cri-dockerd), `restartCount` 0, and `kubectl exec <p> -- cat /sys/fs/cgroup/cpu.max`
changes from `100000 100000` to `200000 100000`.

0.2 **Infeasible / deferred path.** Patch the same pod to more CPU than the node's free allocatable.
✅ record the `PodResizePending` condition reason (`Deferred` vs `Infeasible`) and message.

0.3 **Throttling metrics are scraped often enough.** In Prometheus:
`container_cpu_cfs_throttled_periods_total{namespace="pipeline",pod=~"eurosat-train-.*",container=""}` (pod-level only: cAdvisor sees no container cgroups under cri-dockerd) and
`container_cpu_cfs_periods_total{...}` exist during a training Job, with `namespace` and `pod` labels.
Find the kubelet/cAdvisor ServiceMonitor scrape interval (kube-prometheus-stack). If > 15 s, set
`kubelet.serviceMonitor.cAdvisorInterval` (or the chart's equivalent; check the pinned chart version) to 15s.
✅ both series present; interval recorded.

0.4 **Runtime thread change speeds up torch.** Inside the trainer image (a one-off pod with limit 4 CPU):
20 ResNet-50 train steps at `set_num_threads(2)`, then `set_num_threads(4)`, 20 more steps.
✅ steps/s increases (record the factor); no crash or deadlock from changing the intra-op pool mid-run.

0.5 **Does ScaledJob have a `/scale` subresource?** `kubectl get --raw /apis/keda.sh/v1alpha1 | jq -r '.resources[].name'`.
✅ record the answer; it is the evidence for "VPA cannot target ScaledJob-created pods" (or not).

## VR1: CPU scaling curve (X5): run before any controller work

Purpose: know whether, and up to how many cores, ResNet-50 training here scales. This sets `CPU_MAX`
and is the thesis's justification for the controller.

1.1 `experiments/run_x.py`: new subcommand `x5 --cores 1,2,3,4,6,8 --reps 5 --steps 60`. For each value,
patch the ScaledJob container resources (requests = limits = cores, memory 4Gi) and env
`TORCH_THREADS=<cores>`, `BENCH_MAX_STEPS=<steps>`. Reuse `bench_job()` / `set_bench_steps()`.
Wait for no running Job before each patch (KEDA rollout gotcha). Respect the node: it reports 20 allocatable CPU (Docker driver exposes the host cores, not
`MINIKUBE_CPUS=12`); ≤ 8 cores still leaves room for the stack and inference.
1.2 Output `x5.csv`: cores, rep, images/s computed from steps 11–60 only (skip warm-up), train-phase seconds.
1.3 `experiments/phases.py` (or a small notebook script): speed-up S(n) = ips(n)/ips(1), efficiency S(n)/n,
fit Amdahl's serial fraction.
✅ table + plot in `experiments/x5/results/x5-*/`. Choose `CPU_MAX` = the smallest n where the marginal gain of
the next core < 10%; write it into `versions.env` as `VRESIZE_CPU_MAX`.

## VR2: Trainer changes (`training/train.py`, `training/telemetry.py`, `training/Dockerfile`)

2.1 `cpu_quota_cores()` in `train.py`: read `/sys/fs/cgroup/cpu.max` (`"<quota> <period>"` or `"max <period>"`);
cgroup v1 fallback `cpu.cfs_quota_us` / `cpu.cfs_period_us`; return `max(1, floor(quota/period))`, or
`os.cpu_count()` when unlimited.
2.2 `TORCH_THREADS` accepts `auto` (new default in the manifest) → `cpu_quota_cores()`; a number keeps the
old fixed behaviour (needed by X5).
2.3 In the batch loop of `train()`, every `THREAD_CHECK_EVERY` batches (env, default 10), when
`TORCH_THREADS=auto`: re-read the quota; if it differs from `torch.get_num_threads()`, call
`torch.set_num_threads(new)`, emit a JSON log event `threads` (`old`, `new`, `ts`, `step`) and update the gauges.
2.4 `telemetry.py`:
- Gauges `eurosat_train_threads` and `eurosat_cpu_quota_cores` (label `block`).
- **Counter** `eurosat_train_images_total` (label `block`), incremented by `len(idx)` per batch.
  Reason: the existing `eurosat_train_images_per_second` is an epoch-cumulative average (`seen / (now - t0)`)
  and lags for minutes after a resize; the controller must use `rate(eurosat_train_images_total[1m])`. Keep
  the old gauge for the existing dashboard.
2.5 `evaluate()` already uses `torch.get_num_threads()` for ORT, so it inherits the final value; leave it as is.
2.6 New env `SKIP_DEPLOY=1`: train and evaluate, but skip upload, MLflow candidate registration and
`compare_and_deploy` (needed by X7 so repeated runs do not touch the lineage or the InferenceService).
Log the skip clearly.
2.7 Bump the trainer image (e.g. `0.6`), update `versions.env` and the digest row in `docs/versions.md`.
Unit test: `cpu_quota_cores()` with fake cgroup files (tmp dir, path injectable).
✅ during a running Job, a manual `kubectl patch ... --subresource resize` 2→4 CPU produces a `threads 2→4`
log line within ≤ `THREAD_CHECK_EVERY` batches, `rate(eurosat_train_images_total[1m])` rises, `restartCount` 0.

## VR3: Manifests (`manifests/eurosat/05-scaledjob.yaml`, `versions.env`, `scripts/dev-env.sh`)

3.1 Container in `jobTargetRef.template.spec`:
```yaml
resizePolicy:
  - {resourceName: cpu,    restartPolicy: NotRequired}
  - {resourceName: memory, restartPolicy: NotRequired}   # mandatory: pod restartPolicy is Never
resources:
  requests: {cpu: "2", memory: 4Gi}   # Guaranteed QoS: requests = limits
  limits:   {cpu: "2", memory: 4Gi}   # 4Gi: train ~2.2 GiB + eval ~0.8 GiB in one process
```
and env `TORCH_THREADS: auto`, `THREAD_CHECK_EVERY: "10"`.
3.2 Pod template label `thesis.agh/vresize: "on"` (`jobTargetRef.template.metadata.labels`).
3.3 Starting CPU stays `2` (current baseline) unless Mateusz decides otherwise (open question Q1).
3.4 Decide on `rollout: {strategy: gradual}` (see §2) and comment the choice in the YAML.
3.5 Note in `docs/versions.md`: the trainer moved from Burstable to Guaranteed QoS on <date>; earlier X2
results were measured as Burstable.
✅ `kubectl get pod <trainer> -o jsonpath='{.status.qosClass}'` = `Guaranteed`; a normal block run still
completes and deploys as before.

## VR4: Alerting (`cluster/values/kube-prometheus-stack.yaml`, new `manifests/platform/monitoring/trainer-resize-rules.yaml`)

4.1 Enable Alertmanager in the values file (replace the "cut from Luo" comment with the new reason). Minimal
config via `alertmanager.config`: default receiver `null`; route matching `alertname="TrainerCpuStarved"` →
receiver `vresizer` (webhook `http://vresizer.pipeline.svc.cluster.local:8080/alert`, `send_resolved: false`),
`group_by: [namespace, pod]`, `group_wait: 5s`, `group_interval: 30s`, `repeat_interval: 2m`
(the repeat is the controller's heartbeat; real cooldown is enforced in vresizer, see 5.3). Re-run
`cluster/02-monitoring.sh`. Give Alertmanager small resource requests and record its footprint (it is part
of the stack's idle cost).
4.2 `PrometheusRule` (namespace `monitoring`):
```yaml
- record: trainer:cpu_throttle_ratio:rate1m
  expr: |
    sum by (namespace, pod) (rate(container_cpu_cfs_throttled_periods_total{namespace="pipeline",pod=~"eurosat-train-.*",container=""}[1m]))
    / sum by (namespace, pod) (rate(container_cpu_cfs_periods_total{namespace="pipeline",pod=~"eurosat-train-.*",container=""}[1m]))
- record: trainer:images_per_second:rate1m
  expr: sum by (namespace, pod) (rate(eurosat_train_images_total[1m]))
- record: trainer:cpu_saturation:rate2m        # 2 m: 1 m flaps at evaluation time (spikes VR4)
  expr: |
    sum by (namespace, pod) (rate(container_cpu_usage_seconds_total{namespace="pipeline",pod=~"eurosat-train-.*",container=""}[2m]))
    / sum by (namespace, pod) (kube_pod_container_resource_limits{namespace="pipeline",container="train",resource="cpu"})
- alert: TrainerCpuStarved          # was: throttle ratio > 0.25, which never fires (spikes VR4)
  expr: |                            # was: rate2m > 0.9 for 30s, too slow for one Job (rehearsal 2026-11-08)
    avg_over_time(trainer:cpu_saturation:rate2m[1m]) > 0.85
    and on (namespace, pod) (max by (namespace, pod) (eurosat_train_phase{phase="train"}) == 1)
  for: 0s
  labels: {severity: info, action: vresize}
- alert: TrainerMemoryHigh        # warning only, routed to null; visible in the dashboard
  expr: |
    sum by (namespace, pod) (container_memory_working_set_bytes{namespace="pipeline",pod=~"eurosat-train-.*",container=""})
    / sum by (namespace, pod) (kube_pod_container_resource_limits{namespace="pipeline",container="train",resource="memory"}) > 0.8
  for: 30s
```
cAdvisor series are pod-level (`container=""`); for the single-container Guaranteed trainer the pod cgroup
quota equals the container limit. `kube_pod_container_resource_limits` (kube-state-metrics) does carry
`container="train"`.
Thresholds become rule parameters documented in the thesis (0.85 saturation: 2 m rate averaged over 1 m, no hold, 1 m throughput window). The throttle
ratio stays a recorded series for the dashboard. The chart's default `InfoInhibitor` inhibit rule silences
`severity: info` alerts, so `inhibit_rules: []`.
Check that the PodMonitor-scraped `eurosat_train_phase` carries `namespace` and `pod` labels (Prometheus
Operator adds them by default); adjust the join if not.
4.3 Grafana: add panels to `pipeline-dashboard.yaml`: throttle ratio, CPU limit (status), threads,
`trainer:images_per_second:rate1m`, resize events (vresizer metric), alert state.
✅ during a 2-CPU training run the alert goes Pending → Firing and Alertmanager delivers a POST to a
temporary echo receiver (or vresizer in dry-run, VR5).

## VR5: `vresizer` webhook service (new `vresizer/`, in-cluster Deployment)

5.1 Files: `vresizer/app.py` (stdlib `http.server` or Flask, matching `monitor/`), `vresizer/Dockerfile`,
`manifests/eurosat/07-vresizer.yaml` (ServiceAccount, RBAC, Deployment `replicas: 1` with the same
"plain Deployment on purpose" comment as the monitor, ClusterIP Service, ServiceMonitor). Image
`VRESIZER_IMAGE` in `versions.env`; build and tag-sed lines in `scripts/dev-env.sh` like `MONITOR_IMAGE`.
5.2 Endpoints: `POST /alert` (Alertmanager v4 payload), `GET /healthz`, `GET /metrics`.
5.3 Decision logic: a **pure function** `decide(state) -> Decision`, unit-tested; I/O around it. For each
firing `TrainerCpuStarved` alert with a `pod` label:
1. Read the pod. Skip if it is not Running, lacks label `thesis.agh/vresize=on`, has a `PodResizePending` or
   `PodResizeInProgress` condition, or has annotation `thesis.agh/vresize-stopped`.
2. **Cooldown:** skip if `now - thesis.agh/last-resize-ts < COOLDOWN_S` (default 120 = 2 × the 1 m rate
   window), so samples from before the resize cannot trigger the next step.
3. **Benefit check (hill climbing):** if a previous resize exists, query Prometheus
   `trainer:images_per_second:rate1m{pod=...}`; `gain = ips_now / thesis.agh/ips-before - 1`.
   If `gain < MIN_GAIN` (0.10) → annotate `vresize-stopped=plateau` and stop.
4. **Step:** `target = cur + STEP_CORES` (default 1; `STEP_MODE=mult` → `ceil(cur × 1.5)`), integer cores.
5. **Caps:** `target = min(target, CPU_MAX, cur + node_free - INFERENCE_HEADROOM_CPU)`, where `node_free` =
   node `allocatable.cpu` (20 here) − Σ CPU requests of non-terminal pods on the node (resized pods: use
   `status.containerStatuses[].allocatedResources` when present; never `status.resources`, which is stale
   under cri-dockerd). Current CPU of the trainer = `allocatedResources.cpu`. `INFERENCE_HEADROOM_CPU` default = predictor
   CPU request × its maxReplicas (read from the ISVC, or env). If `target <= cur` → annotate
   `vresize-stopped=capacity` (or `max`).
6. Patch `pods/<p>/resize` with **requests and limits together** (memory untouched); then patch the pod
   annotations `last-resize-ts`, `ips-before` (= `ips_now`), `resize-count`.
   Use `CoreV1Api.patch_namespaced_pod_resize` if the pinned `kubernetes` client has it, else
   `api_client.call_api('/api/v1/namespaces/{ns}/pods/{name}/resize', 'PATCH', ..., content-type
   application/strategic-merge-patch+json)`. A plain JSON merge patch replaces the containers list and is
   rejected (spikes VR0.1).
7. `VRESIZE_MODE=off` → compute and log only (dry-run), no patches.
5.4 Logging: one JSON line per alert decision: `ts, pod, alert_starts_at, action, reason, cpu_from, cpu_to,
ips_before, ips_now, gain, node_free, headroom`, plus the patch response time. Metrics:
`vresizer_decisions_total{action,reason}`, `vresizer_last_patch_timestamp{pod}`, `vresizer_patch_seconds`.
5.5 RBAC: ClusterRole `get, list, watch` on `nodes` and `pods` (node-free computation needs all namespaces);
Role in `pipeline`: `patch` on `pods` (annotations) and `patch` on `pods/resize`; `get` on
`inferenceservices` in `models` if the headroom is read from the ISVC.
5.6 Tests `tests/test_vresizer.py` (pure `decide`): cooldown, plateau stop, capacity cap, CPU_MAX cap,
pending-resize skip, missing label, wrong phase not reachable (alert-level), integer stepping, mult mode.
✅ `pytest` green; with `VRESIZE_MODE=off` a real run logs the decisions it *would* take; with `step` a real
run goes 2→3→4… and stops with a recorded reason; `restartCount` stays 0; the Job completes and deploys.

## VR6: VPA-formula baseline (`experiments/x7/vpa_baseline.py`)

6.1 Query Prometheus over the last N trainer pods (`namespace="pipeline",pod=~"eurosat-train-.*",container=""`, train phase only):
CPU usage `rate(container_cpu_usage_seconds_total[1m])` samples and memory working-set peaks.
6.2 Reproduce the VPA recommender: CPU target = 90th percentile × 1.15 (safety margin); memory target =
peak × 1.15; lower/upper bounds from the 50th/95th percentiles. State in the docstring that VPA's decaying
histograms (24 h CPU half-life) are approximated as equal weights, since all samples fall within hours.
6.3 Output `vpa_baseline.json` (+ the PromQL used) → static condition **S-vpa** in X7.
6.4 Document the structural limit: on Jobs pinned at their CPU limit, usage ≈ limit, so the formula can never
recommend much above the current limit. This is the core argument for a throughput-based controller.
✅ JSON produced from ≥ 5 past Jobs; the argument in 6.4 is visible in the numbers.

## VR7: Experiments (add to `experiments/run_x.py`; map onto M1–M9 / E1–E8 with Mateusz, see Q3)

| ID | What | Conditions | Reps | Output |
|---|---|---|---|---|
| X5 | CPU scaling curve (VR1) | cores ∈ {1,2,3,4,6,8}, fixed threads, `BENCH_MAX_STEPS=60` | 5 | images/s, speed-up, efficiency, Amdahl fit |
| X6 | Resize mechanics | manual resize 2→4 during a bench run; one infeasible request | 20 (+3) | latency chain: patch sent → `allocatedResources` → `ResizeCompleted` event → `cpu.max` seen by trainer (`threads` log) → images/s at 90% of new steady state; `restartCount`; pending reason |
| X7 | Controller vs static sizing, full Jobs | **S2** static 2 CPU (today), **S-max** static `CPU_MAX`, **S-vpa** static VPA-formula, **C1** controller start 1 CPU, **C2** controller start 2 CPU; same block, `SKIP_DEPLOY=1`, full epochs | 5 each | total Job time, train-phase time, reserved core-seconds (∫ CPU limit dt), used core-seconds, #resizes, stop reason, final cores, accuracy (sanity) |
| X8 | Interference with serving (optional) | C2 running while X1-style L2 cold requests hit the predictor; headroom on vs off | 10 | predictor pod Pending time, cold-request latency vs X1 baseline |

7.1 X6 needs `experiments/podwatch.py` to also log `status.containerStatuses[].resources` /
`allocatedResources` changes and pod resize conditions with local ms timestamps.
7.2 X7 conditions: S* = label `thesis.agh/vresize` removed + resources patched; C* = label on, vresizer in
`step` mode. Wait for no running Job between ScaledJob patches.
7.3 Headline analysis: Pareto plot of Job duration vs reserved core-seconds per condition (medians + p95);
expected story: C2 ≈ S-max speed at fewer core-seconds early in the run, S-vpa ≈ S2 (cannot see demand
above the limit). Report honestly if C1 loses to S2 (undersized start costs time).
7.4 Export every CSV to `experiments/results/` and commit before any `minikube delete`.
✅ each experiment's directory has `run.json`, CSVs and plots; numbers reproducible from the CSVs.

## VR8: Thesis notes (no code)

- Why not upstream VPA: no stable `targetRef` for ScaledJob-created Jobs (VR0.5 evidence); recommender reacts on
  hours-to-days timescales via decaying histograms; usage-capped recommendations on throttled pods; `InPlaceOrRecreate`
  can fall back to eviction, which kills a `Never`/`backoffLimit: 0` Job. VPA's formula is used as a baseline only (S-vpa).
- Design lineage: Luo 2023 uses Prometheus alert rules + a Flask webhook to trigger *retraining*; here the same
  pattern triggers *resource* changes.
- In-place resize facts: KEP-1287 (alpha 1.27, beta 1.33, GA 1.35); QoS is immutable → requests and limits move
  together; `restartPolicy: Never` forces `NotRequired`; memory decrease is best-effort → not used.
- A deferred/infeasible resize does not trigger the Cluster Autoscaler (the pod is already scheduled), so the
  node-level scaling of Phase 3 stays a separate mechanism.
- GPU: GPUs and other extended resources are not resizable in place; out of scope.
- Reproducibility: changing the thread count changes floating-point reduction order → runs with the same seed are
  not bit-identical across conditions; compare accuracy statistically.
- Limitation: single-node Minikube; the CPU-scaling curve (X5) bounds the achievable benefit.

## Open questions for Mateusz (ask before VR3 / VR7)

- **Q1** Controller start size: 2 CPU (C2, comparable with today) as the main condition, with C1 (deliberately undersized) as a secondary condition. Confirm.
- **Q2** Lasoń's confirmation of the "different dimensions" framing (§2).
- **Q3** Mapping X5–X8 onto the existing M1–M9 / E1–E8 IDs (definitions are not in the repo).

## Suggested order / milestones

1. VR0 spikes → 2. VR1 / X5 (go/no-go: if speed-up from 2→4 cores is < 20%, stop and report) → 3. VR2 trainer →
4. VR3 manifests → 5. VR5 vresizer in dry-run → 6. VR4 alerting end-to-end → 7. vresizer `step` mode →
8. VR6 baseline → 9. X6 → 10. X7 → 11. X8 (optional) → 12. export + commit results.
