# Plan: online evaluation, drift, canary promotion, cold/warm measurement

Implementation plan for Claude Code. Repo: `~/Enigneering_thesis`. Read this whole file before starting;
work through the workstreams in order (WS0 → WS7). Each task lists files, what to change and an
acceptance check. Do not start a later workstream until the previous one's acceptance checks pass.

## 0. Context

Thesis: *Scaling of Kubernetes Cluster Resources for CT/CD Pipelines for ML* (AGH, supervisor Lasoń).
Central axis: **KEDA (training, 0→1→0)** vs **Knative/KServe (inference, scale-to-zero)**.
Reference work: Luo 2023, CTCD-e pipeline (KFP + Iter8 + Prometheus monitor).

Current pipeline: driver uploads `block_XX.npz` to MinIO → MinIO notification → RabbitMQ
`eurosat-blocks` → KEDA ScaledJob `eurosat-train` (maxReplicaCount 1) → `training/train.py`
fine-tunes ResNet-50 on the new block → evaluates ONNX on the fixed `test_full.npz` →
`compare_and_deploy.py` promotes if `acc > champion_acc + MARGIN` → patches InferenceService `models/eurosat`.

Research question:
> What does scale-to-zero cost (cold-start latency) and save (idle reserved resources) for event-driven
> training (KEDA) and request-driven inference (Knative/KServe), and under which workload is it worth it?
> This is evaluated inside a CT/CD loop with online evaluation and drift.

## 1. Decisions (locked)

| Topic | Decision |
|---|---|
| Model | Keep **ResNet-50** (large artifacts make cold-start phases measurable) |
| Promotion data | **Online**: each block = production traffic. The candidate trained on block *k* is compared with the champion on block *k+1* (never on *k*) |
| Comparison | **Paired shadow**: every request of the eval block goes to both `prev-` (champion) and `latest-` (candidate) tag URLs; **McNemar exact test** (p < 0.05, candidate must win) **+ p95 latency SLO** |
| Traffic split | KServe-native `canaryTrafficPercent` + `serving.kserve.io/enable-tag-routing`. **No Iter8** (no upstream commits since Aug 2024; KServe covers traffic split, our runner covers analysis) |
| Orchestration | **No KFP / Argo**. KEDA ScaledJob + Python job is enough, and keeps scaling measurements free of workflow-engine overhead (justify in thesis) |
| Retraining trigger | **Performance-based only**: the monitor publishes a retrain message when champion live accuracy on a block < τ, or drops by > δ from its baseline after the last promotion |
| Drift | **Covariate only**, deterministic and seeded, blocks stay class-stratified |
| Static test set | **Reporting only** (forgetting / regression check), never used for decisions |
| Monitor + decider | **In-cluster Deployment** (`monitor`). The driver stays on the host and only simulates the outside world (requests + labels) |
| Training lifecycle | **Classic KEDA ScaledJob behaviour**: one message → one Job → one pod → one block → process exits. Every training run is cold by design; there is no warm training process. Training cold-start conditions are therefore **L1 (image not cached) vs L2 (image cached on node)** only. State it explicitly in the thesis as the ScaledJob's intended semantics |

Superseded during discussion (do NOT implement): val/test split of the static set and static-set McNemar
promotion; Iter8; KFP/Argo; ScaledObject-based warm worker; separate warm Deployment.

Deferred (do NOT implement now): application-level warm training reference (worker loop with an
`IDLE_TIMEOUT_S` keep-alive, champion/test set kept in memory). Not a KEDA feature; it would be our own code.
Possible future work. Also deferred: per-block 10% holdout as an offline pre-deploy gate.

## 2. Constraints (supervisor, binding)

- No two scaling mechanisms on the same object. KEDA only for training, Knative only for inference.
- No VPA, no distributed training/Ray, no large stream generation (only append blocks of one dataset).
- No config-management scope. `maxReplicaCount: 1` stays (strict incremental lineage).
- Pin image digests; record every version in `docs/versions.md` / `versions.env`.

---

## WS0: Verification spikes (do first, document results in `docs/spikes.md`)

0.1 **Tag routing under Kourier.** Deploy `eurosat` with two revisions, `canaryTrafficPercent: 10` and
the tag-routing annotation. Read `kubectl get isvc eurosat -n models -o jsonpath='{.status.components.predictor}'`.
Confirm that the `prev-` and `latest-` URLs resolve through Kourier NodePort with the correct Host header
(remember: plain predictor host works, the top-level ISVC URL 404s in Knative-without-Istio mode).
✅ curl to both tag hosts returns predictions from the expected revision.

0.2 **Promote / rollback semantics.** Verify: (a) removing `canaryTrafficPercent` → candidate gets 100%;
(b) `canaryTrafficPercent: 0` → traffic pinned to the previous rolled-out revision; (c) after a rollback,
patching a *new* candidate `storageUri` + canary creates a split between the *champion* revision and the
new one (not the rejected one). If (c) fails, rollback = patch `storageUri` back to the champion URI
without canary (costs one cold start; document it).
✅ written decision on which rollback procedure `compare_and_deploy.py` uses.

0.3 **Activator in path.** Record Knative `target-burst-capacity` and whether the activator stays in the
warm request path (`kubectl get sks -n models`: mode Proxy vs Serve). Decide a fixed setting for all runs.
✅ setting recorded in `docs/versions.md`.

## WS1: Drift in the data generator

Files: `data/make_blocks_images.py`, new `experiments/x4/calibrate_drift.py`.

1.1 Add `drift(x, t, kind, rng)` (deterministic, uint8 in/out) with kinds:
`haze` (blend toward bright grey), `season` (lower G, raise R), `illum` (darker, lower contrast),
`blur` (gaussian sigma ∝ t, spatial axes only), `noise` (gaussian, seeded). `t ∈ [0,1]`.
1.2 Add `--drift-schedule` (JSON/YAML file, default `data/drift_schedule.yaml`) mapping block index →
`{kind, t}`. Default schedule:
- blocks 0–5: clean
- blocks 6–12: `haze`, t linear 0 → 0.8
- block 13–17: `season`, t = 1.0 (sudden)
- blocks 18–20: clean (recurring revert)
1.3 `test_full.npz` stays **clean** (forgetting check). Write the schedule + per-block drift params + seed
into `manifest.json`. Re-running with the same seed gives byte-identical blocks (assert via sha256).
1.4 `calibrate_drift.py`: load the block-0 champion ONNX (or train one locally), score the clean test set
under each kind at t ∈ {0.2, 0.4, 0.6, 0.8, 1.0}, print the accuracy table. Tune the default schedule so the
drift phases cause a **5–15 pp** live-accuracy drop.
✅ manifest contains drift params; calibration table saved to `experiments/x4/results/drift_calibration.csv`.

## WS2: Training worker (`training/train.py`, `training/telemetry.py`)

2.1 **Early timestamps.** First line of `train.py` (before heavy imports): `T_PROCESS_START = time.time()`.
After imports: `T_IMPORTS_DONE`. Expose as absolute-timestamp gauges
(`eurosat_process_start_timestamp`, `eurosat_imports_done_timestamp`) and also log JSON.
Change `telemetry.phase()` to additionally emit `eurosat_phase_start_timestamp` / `..._end_timestamp`
(absolute epoch seconds, ms precision). Scrape interval then no longer limits precision.
2.2 **New message source.** The training queue is now `eurosat-retrain` (published by the monitor, WS4),
message body `{"block_key": "...", "reason": "...", "live_acc": ...}`. Keep a parser fallback for the old
MinIO event format. Remove the MinIO→RabbitMQ bucket notification for the blocks prefix
(`cluster/06-minio.sh` / `08-rabbitmq.sh`); blocks are uploaded to `datasets/eurosat/blocks/` without triggering anything.
2.3 **Worker loop + keep-alive.** Refactor `run()` into `process(block_key, state)`; add `worker()`:
`basic_get(auto_ack=False)` → process → `basic_ack` **only after** candidate upload + deploy step succeeded.
If no message: wait until `IDLE_TIMEOUT_S` (env, default 0) elapses, then exit. Emit gauges
`eurosat_worker_idle_seconds_total`, `eurosat_worker_blocks_processed`, label `warm="0|1"` per block
(1 = processed by an already-running process).
2.4 **AMQP heartbeat safety.** Training blocks ~11 min. Run `process()` in a worker thread; the main thread
keeps the connection serviced (`conn.process_data_events(time_limit=1)` loop) and acks via
`conn.add_callback_threadsafe`. Delivery tags are channel-scoped, so the ack MUST go on the same
channel. Do not "close, train, reconnect, ack": that is impossible, and acking before training is
at-most-once and can lose blocks.
2.5 **Warm state cache.** `state` caches the test set and champion weights. Before each block, HEAD
`champion.json` and compare the ETag; reload weights if the champion changed (promotion happens outside the job now).
2.6 **No promotion in the job.** After training: export ONNX, (optional, env `EVAL_STATIC=1`, default 1)
evaluate on the clean static test set (reporting only, its own phase), upload candidate, then call
`compare_and_deploy.deploy_canary(cand)` and write `candidate.json`. MLflow tags: `role=candidate`,
`static_test_accuracy`, `trained_on_block`.
2.7 **Startup-only benchmark mode.** Env `BENCH_MAX_STEPS` (e.g. 1): train only N batches and skip static eval,
so cold/warm start micro-benchmarks don't cost 11 min per repetition. Startup phases are unchanged.
2.8 Manifest `manifests/eurosat/05-scaledjob.yaml`: queue → `eurosat-retrain`; add `IDLE_TIMEOUT_S`;
`activeDeadlineSeconds` large enough for keep-alive runs (or computed from IDLE_TIMEOUT_S + 30 min);
keep `maxReplicaCount: 1`.
✅ kill the pod mid-training → message is redelivered and processed by the next Job (no lost block).
✅ with `IDLE_TIMEOUT_S=600` two blocks published 2 min apart are processed by one pod, second labelled `warm=1`.

## WS3: Deploy logic (`training/compare_and_deploy.py`)

> **Superseded for state storage** by [`plan-mlflow-registry.md`](plan-mlflow-registry.md) (2026-11-14): champion/candidate are MLflow registry aliases, the JSON files and `history.jsonl` are gone; the ISVC logic below is unchanged.

Split into a small library used by the trainer (deploy) and the monitor (decide):
- `read_champion()`, `read_candidate()`, `write_*()`: JSON in `models/<prefix>/` (champion.json, candidate.json, history.jsonl append)
- `deploy_canary(cand)`: if no ISVC/champion → create ISVC at 100% and write champion.json (bootstrap,
  block_00). Else patch `storageUri` + `canaryTrafficPercent` (env, default 10) + tag-routing annotation.
- `promote(cand)`: remove `canaryTrafficPercent`, champion.json ← candidate, clear candidate.json.
- `rollback()`: procedure chosen in WS0.2; clear candidate.json; record in history.
- `tag_urls()`: read `status.components.predictor` → `{"champion": prev_url, "candidate": latest_url}` or champion only.
Keep `minReplicas: 0`, resources as today. Record every promote/rollback with timestamps in `history.jsonl`.
✅ unit test with a mocked k8s API for the patch bodies; manual run against Minikube.

## WS4: Monitor / decider service (new `monitor/`, in-cluster Deployment)

> **Superseded for state storage** by [`plan-mlflow-registry.md`](plan-mlflow-registry.md) (2026-11-14): models come from the MLflow registry, decisions are version tags + runs in `eurosat-decisions`, the monitor's own state is in bucket `monitor`.

Small FastAPI (or aiohttp) app, namespace `pipeline`, ~100m CPU / 128Mi, `replicas: 1`, plain Deployment
(no autoscaler). It holds state in MinIO (`models/<prefix>/monitor_state.json`) so a restart is safe.
Files: `monitor/app.py`, `monitor/Dockerfile`, `manifests/eurosat/06-monitor.yaml` (Deployment, Service, ServiceMonitor, RBAC to patch ISVCs in `models`).

Endpoints:
- `GET /targets` → URLs the driver must call for the next block (champion only, or champion + candidate) and the eval role.
- `POST /records` (batch) ← driver: `{block, idx, role, pred, label, latency_ms, cold_flag, t_send, t_recv}`.
- `POST /block_done {block, block_key}` ← driver after the block is fully replayed and uploaded.

Logic on `block_done`:
1. Compute champion live accuracy on the block (+ candidate, if evaluated) → Prometheus gauges
   `live_accuracy{role,block}`, `live_p95_latency_ms{role,block}`, `live_mean_confidence{role,block}` (optional, label-free drift signal if the predictor returns logits).
2. If a candidate was evaluated on this block: McNemar exact on the paired outcomes; promote if `b > c`,
   p < `ALPHA` (0.05) and candidate p95 ≤ `SLO_P95_MS`; else rollback. Gauge `decision{block}` (1/0), history entry.
3. Retrain trigger (performance-based): if no candidate is pending AND (`acc < TAU` OR `baseline − acc > DELTA`)
   → publish `{"block_key": <this block>, ...}` to `eurosat-retrain`. Baseline = champion live accuracy on
   the first block after its promotion. Bootstrap: if no champion exists, publish block_00 unconditionally.
4. Never trigger a new retrain while a candidate is under evaluation (one candidate at a time).
Config via env: `TAU`, `DELTA`, `ALPHA`, `SLO_P95_MS`, `CANARY_PERCENT`.
✅ replaying a drifted block with a stale champion publishes exactly one retrain message; next block yields one decision.

## WS5: Driver (`experiments/driver.py`, runs on host)

- Iterates blocks per `manifest.json`. For each block: `GET /targets` → replay every image (batch size and
  request rate configurable) to each target URL through Kourier NodePort (Host header), time each request
  client-side with `time.perf_counter_ns()` and wall-clock ms; `cold_flag` = first request after an idle gap.
- POST records in batches; upload the block to `datasets/eurosat/blocks/`; `POST /block_done`.
- Inter-block policy: `--wait-for-idle` (default): wait until no training Job is running and no candidate is
  pending a deployment that is not yet Ready, then wait `--gap-s` seconds (gap = experiment variable for the inter-arrival sweep).
- Writes per-request CSV to `experiments/results/<run_id>/requests.csv` and a run manifest (git SHA, versions.env, args).
✅ a full 21-block run completes end-to-end on Minikube without manual intervention.

## WS6: Instrumentation for cold/warm measurement

6.1 `experiments/podwatch.py`: kubernetes `watch` on pods in `models` and `pipeline`, log every event with
**local ms timestamps** (K8s timestamps are 1 s resolution): created, scheduled, init container
(storage-initializer) start/end, container start, Ready, deletion. Output `podevents.csv` keyed by pod/revision/job.
6.2 Derived phases (script `experiments/phases.py`):
- **Serving cold**: request sent → pod created → scheduled → image pulled → storage-initializer done →
  container started → Ready → first response; then first-inference vs steady-state warm latency.
- **Training cold**: retrain message published (monitor log ts) → Job created → pod scheduled → image pulled →
  `process_start` → `imports_done` → `load_data` end → `train` start. Warm path: message → `load_data` (block only) → train.
- KEDA polling wait reported separately (expected U(0, pollingInterval)).
6.3 Warmth levels used in all results: **L1** cold image (`crictl rmi` before run), **L2** cold pod (image cached),
**L3** warm (running pod / process with state). L0 (new node) only in Phase 3.
6.4 Resource side: reserved vs used CPU/memory-seconds per pod from kube-state-metrics + cAdvisor
(Prometheus queries saved in `experiments/queries/*.promql`); export CSV at the end of every run.
6.5 Warm-up gate after cluster restart: pre-pull images, one throwaway request + one throwaway bench job,
then verify all pods are scaled to zero before measuring. Script `experiments/warmup_gate.sh`.
✅ for one serving cold start and one training cold start the phase breakdown sums to the measured total within ±1 s.

## WS7: Experiments (map onto existing M1–M9 / E1–E8; their definitions are NOT in the repo, so ask Mateusz before renaming)

| ID | What | Conditions | Reps | Output |
|---|---|---|---|---|
| X1 | Serving cold vs warm | L1, L2, L3 (`minReplicas` 0 vs 1) | 30 each | phase breakdown, median/p95 |
| X2 | Training cold vs warm | `IDLE_TIMEOUT_S` 0 (L1, L2) vs ∞ (L3), `BENCH_MAX_STEPS=1` | 30 each | phase breakdown |
| X3 | Inter-arrival sweep, both sides | gap ∈ {30, 60, 90, 120, 300, 600 s}; Knative defaults; KEDA keep-alive T ∈ {0, 90, 300 s} | 10 per point | cold-request fraction, added latency vs saved reserved resource-seconds (break-even) |
| X4 | End-to-end drift scenario | default drift schedule, performance-based trigger, full epochs | 3 seeds | live accuracy per block, #retrain jobs, time-to-recovery, promotions/rollbacks, static-set forgetting, canary cold starts, resource-seconds |

Headline analysis: relative overhead `r = (T_cold − T_warm) / T_warm` per side (expected: training ≈ few %,
serving ≫ 100×), plus the break-even curve from X3. Report medians + p95, never means only.

## WS8: Thesis text (notes for the writing phase, no code)

- Why online evaluation (Luo-style) instead of a static set; the static set's role is forgetting only.
- Why no Iter8 (unmaintained; KServe canary + paired McNemar is equivalent and simpler).
- Why no KFP/Argo (single-step job; workflow engine would add its own pod scheduling and overhead to measurements).
- Warmth levels, phase decomposition, ms-resolution instrumentation, known limitations
  (local NodePort vs cloud LoadBalancer, at-least-once processing, synthetic drift).

## Suggested order / milestones

1. WS0 spikes → 2. WS3 + WS2 (deploy lib, worker) → 3. WS4 monitor → 4. WS5 driver → 5. WS1 drift + calibration →
6. WS6 instrumentation + warm-up gate → 7. X1, X2 → 8. X3 → 9. X4 → 10. export all CSVs to `experiments/results/` and commit before any `minikube delete`.
