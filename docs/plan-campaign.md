# Plan: measurement campaign (E1–E8), Grafana capture, two-day schedule

Implementation plan for Claude Code. Repo: `~/Enigneering_thesis`. Read this whole file, then
`docs/plan-online-eval.md` §1–§2, `docs/plan-addendum-coldstart-confidence.md` and
`docs/plan-vertical-resize.md` §1–§2 before starting. Work through the workstreams in order (CP0 → CP11).
Each task lists files, what to change and an acceptance check (✅). Do not start a later workstream until
the previous one's checks pass. Record spike results in `docs/spikes.md`, versions and changed defaults in
`versions.env` + `docs/versions.md`, as for the earlier plans.

## 0. Context

The pipeline, instrumentation and vertical-resize controller exist. Measured so far: one X4 run
(`x4-seed0-20261102-195108`, before the drift recalibration, `git_dirty: true`, trainer Burstable), the CPU
scaling curve X5 (`x5-20261107-234541`, `CPU_MAX` = 4) and the VPA-formula baseline
(`vpa-baseline-20261107-235101`, `s_vpa_cores` = 2). X1, X2, X3, X6, X7 have no results.

This plan prepares and runs the final measurement campaign. The supervisor confirmed the vertical-resize
hybrid (E6–E8) as part of the thesis on 2026-11-08.

Thesis axis: three dimensions of scaling cluster resources for CT/CD:
1. horizontal from zero, request-driven (Knative/KServe): E1, E3;
2. number of Jobs, event-driven (KEDA ScaledJob): E2, E5;
3. vertical in-place during a Job (vresizer): E6, E7, E8.

Node-level scaling (Cluster Autoscaler) is out of scope; state it in the thesis.

## 1. Experiment IDs (thesis numbering ↔ `run_x.py`)

| Thesis ID | `run_x.py` | What | n | Est. time |
|---|---|---|---|---|
| E1 | `x1` | Serving cold start decomposition, L1 / L2 / L3, batch 16 (+ batch 1 in L2, L3) | 20 per level (batch 1: 10) | ~1 h |
| E2 | `x2` (+ new level `WARMPOD`) | Training cold start decomposition, L1 / L2 / warm pod | 20 per level | ~1 h |
| E3a | `x3a` (new) | Sparse Poisson traffic, λW ∈ {0.25, 0.5, 1, 2, 4}, `minReplicas: 0` only | 60 requests per point | ~4.6 h |
| E3b | `x3b` (new) | Staircase λ up and down, 0 → N → 0 pods, 6 levels | 3 runs | ~2.3 h |
| E5 | `x4` × 3 seeds | CT/CD loop with drift + reliability table | 3 seeds | ~5 h |
| E6 | `x5` | CPU scaling curve | done | – |
| E7 | `x6 --reps 1 --infeasible 1` | One illustrative in-place resize + one infeasible request | 1 + 1 | ~15 min |
| E8 | `x7` | Controller vs static sizing: S2, Smax, C1, C2 | 5 per condition | ~2 h |

E4 was merged into E3 (as E3b); renumber to E1–E7 when writing the thesis, not in code.
`Svpa` is not run: the VPA formula recommends 2 cores, i.e. the S2 configuration (state this in the thesis).

## 2. Decisions (locked)

| Topic | Decision |
|---|---|
| Knative concurrency target | `autoscaling.knative.dev/target: "1"` on the `eurosat` ISVC for **all** experiments. With the default (100 at 70%) and ~1 req/s per CPU pod, serving never scales above one pod |
| Max replicas | `maxReplicas: 3` (unchanged). Capacity ≈ 3 req/s (one CPU-limited pod ≈ 1 req/s at batch 16), so E3b tops out at 3 req/s |
| Stable window | `autoscaling.knative.dev/window: "6s"` for all experiments (shortens the wait-for-zero from ~90 s to ~36 s). Exception: one control point of E3a at the default 60 s. Cold-start phases do not depend on the window; the thesis says so |
| `scale-to-zero-grace-period` | stays at the global default (30 s); not changed |
| Load generator for E3 | **open-loop** (asyncio), exponential inter-arrivals with a fixed seed. Sends never wait for responses. `hey -c` is closed-loop and is not used |
| E3a `minReplicas: 1` | **not measured**: zero cold starts, reserved = R × duration, warm latency from E1. Computed in analysis |
| Trainer memory | requests = limits = **5Gi** in every condition (VPA baseline peak 3.51 GB = 82% of 4Gi; more threads may raise it) |
| E8 | `EVAL_STATIC=0`, `SKIP_DEPLOY=1`, full epochs, conditions interleaved per repetition (S2, Smax, C1, C2) × 5 |
| Serving n | 20 per level (95% CI of the mean ≈ ±0.22 s at σ ≈ 0.5 s from X4); batch 1 in E1: 10 per level for now |
| X4 pilot | The X4 run of 2026-11-02 is **dropped** from the thesis. E5 is a fresh run of the same scenario (3 seeds) under the campaign settings |
| E8 n | 5 per condition (Mann–Whitney 5 vs 5 can reach p = 0.008; 3 vs 3 never below 0.10). Never below 4 |
| Concurrency | **Nothing runs in parallel.** All experiments share one node |
| Grafana | PNG via Grafana Image Renderer, CSV via Prometheus `query_range`, TSDB snapshot at the end of each day. The renderer is scaled to 0 while measuring |

## 3. Constraints

- Everything from `plan-online-eval.md` §2 and `plan-vertical-resize.md` §2 stays.
- Pin image digests; every changed default goes into `versions.env` and `docs/versions.md` with the date.
- `docs/versions.md`: note that from this campaign on the predictor runs with `target 1`, `window 6s`,
  `maxReplicas 3`, the trainer with 5Gi Guaranteed. X4 (2026-11-02) ran with the old settings; it is
  dropped from the thesis and its directory stays only as a pilot record.

---

## CP0: Spikes (do first, record in `docs/spikes.md`)

0.1 **Knative metric names on 1.20.** Port-forward Prometheus and list
`curl -s localhost:9090/api/v1/label/__name__/values | jq -r '.data[]' | grep -Ei 'activator|autoscaler|revision|queue|kn_'`.
Record the names of: activator request count + latency histogram, queue-proxy request count + latency
histogram, autoscaler desired / actual / requested pods, panic mode. CP8 uses exactly these names.
✅ table of the names in `docs/spikes.md`.

0.2 **Window annotation reaches the revision and shortens W.** Patch the ISVC with `window: "6s"`, send one
request, measure from the last response to pod deletion (podwatch).
✅ W recorded (expect ~36 s); `kubectl get revision -n models -o yaml` shows the annotation.

0.3 **Scaling above one pod works.** With `target: "1"`, `maxReplicas: 3`, send 2.5 req/s open-loop for 3 min
(quick script, or CP3 when done).
✅ 3 predictor pods Ready; record time from first request to N Ready.

0.4 **Node memory.** `kubectl describe node | grep -A8 Allocatable` and the memory use of the idle stack.
✅ allocatable memory recorded; 3 predictor pods (~560 MiB each) + trainer 5Gi + stack fit with ≥ 2 GiB headroom.

0.5 **kube-state-metrics after resize** (open question from VR0). During one manual resize check whether
`kube_pod_container_resource_limits{container="train",resource="cpu"}` follows the new value.
✅ answer recorded; CP8 annotation query uses it or falls back to `vresizer_last_patch_timestamp`.

## CP1: Serving configuration (`training/compare_and_deploy.py`, `versions.env`)

1.1 Add to `ANNOTATIONS`: `autoscaling.knative.dev/target` and `autoscaling.knative.dev/window`, values from
`versions.env` (`KNATIVE_TARGET=1`, `KNATIVE_WINDOW=6s`). Set `maxReplicas` from `PREDICTOR_MAX_REPLICAS=3` (same value as today, now a named parameter).
Keep `minReplicas: 0`, `target-burst-capacity: -1`, resources unchanged.
1.2 Add a helper in `run_x.py`: `set_isvc_annotations(**kv)` (merge patch on `metadata.annotations`), used by
the E3a control point to switch `window` to `60s` and back.
1.3 Apply to the live ISVC (one patch; this creates a new revision of the champion).
✅ unit test for the patch body; live ISVC and its latest revision carry the annotations; CP0.2 and CP0.3 pass.

## CP2: Trainer configuration (`manifests/eurosat/05-scaledjob.yaml`, `experiments/run_x.py`)

2.1 Memory requests = limits = `5Gi` in the ScaledJob. `set_cpu(cores, memory=...)` default → `"5Gi"`.
2.2 `x7`: drop `Svpa` from the default conditions (keep the code path), add `EVAL_STATIC=0` to the `set_env`
call and restore `EVAL_STATIC=1` in `finally`.
2.3 `x6`: make `--reps 1 --infeasible 1` work without errors (E7 is illustrative).
✅ trainer pod `qosClass` = `Guaranteed`, memory limit 5Gi; a dry `x7 --reps 1` finishes all four conditions
and restores the env.

## CP3: Open-loop load generator and E3 (`experiments/loadgen.py` new, `experiments/run_x.py`)

3.1 `loadgen.py`: asyncio client (`httpx.AsyncClient` or `aiohttp`; add to `pyproject.toml`), reusing
`driver.Target` for the Kourier NodePort + Host header. Input: a profile = list of segments
`{rate_rps, duration_s | n_requests, label}`. For each segment draw inter-arrival times with
`random.Random(seed).expovariate(rate)` and fire each request as its own task at its scheduled time,
**independent of earlier responses**. Per request record `segment, rate_rps, seq, t_sched, t_send, t_recv,
latency_ms, status`. Same request body as `x1` (batch 16).
3.2 `x3a` subcommand: `--lw 0.25,0.5,1,2,4 --n 60 --w-s <measured W from CP0.2> --seed 0`. For each point:
`wait_zero_pods`, then run a segment with `rate = λW / W` and `n_requests = n + 1`; the first request (always
cold after the zero-wait) is a burn-in and is flagged `burnin=1`. Points in a seeded random order.
`--control-point 1` additionally runs λW = 1 with `window: 60s` (switch with `set_isvc_annotations`,
then back to `6s`) and its own measured W.
3.3 `x3b` subcommand: start at zero pods, staircase up and down. Default levels
`1/60, 0.1, 0.5, 1, 2, 3` req/s (6 levels; 1/60 shows scale-to-zero between requests, 3 req/s ≈ capacity of 3 pods and shows saturation), `--hold-s 240` per level, then the same levels down, then
idle until all predictor pods are gone. `--runs 3`.
3.4 Cold flag: a request is cold if **no predictor pod was Ready at `t_send`**. Compute it in analysis from
`podevents.csv` (podwatch), not from a latency threshold. Keep the latency threshold only as a sanity check.
3.5 Pod timeline for E3b: from podwatch (Ready / deleted per pod) plus, if CP0.1 found them, Prometheus
desired / actual pods exported in CP9.
✅ at 3 req/s the achieved rate is within 5% of the target, and the send-time inter-arrivals pass a KS test
against the exponential (p > 0.05); E3b reaches 3 pods and returns to 0; a 5-minute dry run of each
subcommand produces `samples.csv` + `podevents.csv`.

## CP4: E2 warm-pod mode (`training/train.py`, `experiments/run_x.py`)

4.1 `train.py`: env `BLOCK_KEY` (or `--block-key`). When set, skip AMQP entirely and process that block
once (no ack, no queue). Telemetry unchanged.
4.2 `x2 --level WARMPOD`: create one pod from the ScaledJob container spec (same image digest, resources,
env, plus `BENCH_MAX_STEPS=1`, `SKIP_DEPLOY=1`, `BLOCK_KEY=eurosat/blocks/block_00.npz`), command
`sleep infinity`, **without** the `scaledjob.keda.sh/name` label. For each repetition:
`kubectl exec <pod> -- python train.py` and parse the telemetry lines from stdout. Delete the pod at the end.
4.3 Record the same columns as `x2` plus the telemetry phases (`process_start` → `imports_done` →
`load_data` → `train` start).
✅ 20 repetitions run with no KEDA Job created (check `kubectl get jobs -n pipeline`); phases present per rep.

## CP5: E5 loop and sleep detection (`experiments/run_x.py`, `experiments/driver.py`)

5.1 `x4` accepts `--seeds 0,1,2` and runs them back to back (it already resets the pipeline per seed).
5.2 `driver.py`: detect wall-clock jumps (compare `time.monotonic()` and `time.time()` deltas, and any
single block taking > 10× the median). Write a `warning` field into `blocks.csv` and log it. Do not abort.
✅ two-seed dry run with 3 blocks each finishes unattended; a forced `sleep` longer than the threshold in a
test produces the warning.

## CP6: vresizer end-to-end acceptance (`VRESIZE_MODE=step`)

6.1 Set `VRESIZE_MODE=step` in `versions.env`, redeploy vresizer. Run one full training Job with the label on,
starting at 2 CPU.
✅ resize 2 → 3 → 4 with a recorded stop reason (`max` or `plateau`), `restartCount` 0, Job succeeds;
decision log lines present; result written to `docs/spikes.md` (this acceptance is missing from VR5).

## CP7: Metric sources (`training/telemetry.py`, `monitor/app.py`, `experiments/driver.py`, `experiments/phases.py`)

7.1 Trainer: gauge `eurosat_message_published_timestamp{block}` from the message field `t_published`.
7.2 Monitor: gauges `mcnemar_b`, `mcnemar_c`, `mcnemar_p` (label `block`) on every decision;
`drift_t{block, kind}` from drift parameters the driver sends in `POST /block_done` (read from
`manifest.json`). Keep everything in `monitor_state.json`.
7.3 `phases.py`: the `runtime_start` phase is negative (−0.14 s, −0.40 s in X4) because a 1 s Kubernetes
timestamp meets ms telemetry. Take the container-start boundary from podwatch local ms; if not available,
merge `runtime_start` into `imports`.
✅ unit tests updated; no negative phase in a re-run of `phases.py` on the X4 directory.

## CP8: Grafana dashboards (`manifests/platform/monitoring/`)

Every dashboard is a ConfigMap with label `grafana_dashboard`, like `pipeline-dashboard.yaml`, with a
**fixed `uid` and fixed panel `id`s** (CP9 renders by id). Use the metric names from CP0.1.

8.1 New `serving-dashboard.yaml` (uid `thesis-serving`): predictor pods by phase (stacked); desired vs
actual pods + panic mode; request rate (activator, queue-proxy); server-side latency p50/p95
(`histogram_quantile` over the queue-proxy histogram); activator latency p95; cold start per pod table
(`kube_pod_status_scheduled_time - kube_pod_created`, `kube_pod_start_time - kube_pod_status_scheduled_time`,
`kube_pod_status_ready_time - kube_pod_start_time`, `max by (pod)`, `namespace="models"`).
8.2 New row in `pipeline-dashboard.yaml` "Cold start per Job": stacked bars per pod of
`kube_pod_created - eurosat_message_published_timestamp`, `kube_pod_start_time - kube_pod_created`,
`eurosat_process_start_timestamp - kube_pod_start_time`, `eurosat_imports_done_timestamp - eurosat_process_start_timestamp`,
`eurosat_phase_duration_seconds{phase="load_data"}`; stat: startup share of Job time. Add an annotation for
CPU limit changes (query per CP0.5).
8.3 New `resources-dashboard.yaml` (uid `thesis-resources`): reserved vs used CPU per namespace
(`kube_pod_container_resource_requests` vs `rate(container_cpu_usage_seconds_total{container=""}[1m])`);
cumulative core·s over `$__range` (subquery, step 10s); utilisation gauge used / reserved.
8.4 New `ctcd-dashboard.yaml` (uid `thesis-ctcd`): bar charts per block of `live_accuracy` (champion vs
candidate), `live_mean_confidence`, `drift_t`; table of `decision`, `retrain_requested`, `mcnemar_p`.
8.5 All dashboards: Grafana annotations from the API (tags `experiment`, `run_id`) shown on every time panel.
✅ each dashboard loads with data during a dry run of the experiment it serves; no panel shows "No data"
because of a wrong metric name.

## CP9: Automatic capture (`experiments/capture.py`, `experiments/capture.yaml`, `experiments/grafana.py`, `cluster/values/kube-prometheus-stack.yaml`)

9.1 Values: `grafana.imageRenderer.enabled: true`; `prometheus.prometheusSpec.enableAdminAPI: true`;
retention ≥ 30d on the existing PVC. Re-run `cluster/02-monitoring.sh`. Scale the renderer Deployment to 0
by default.
9.2 `grafana.py`: create a service account + token once via the Grafana API (admin password from the existing
secret), store it in `secrets/grafana-token` (gitignored). Helpers: `annotate(text, tags, t_ms)`,
`render(uid, panel_id, t_from_ms, t_to_ms, path, width=1800, height=600)` using
`/render/d-solo/<uid>/_?orgId=1&panelId=<id>&from=..&to=..&width=..&height=..&theme=light&tz=Europe/Warsaw`.
9.3 `Campaign` (`run_x.py`) and `driver.py`: write `t_end` into `run.json` on close; call `annotate` at start
and end with `experiment`, `run_id`, `condition`; write Grafana dashboard links with `from`/`to` into `run.json`.
9.4 `capture.yaml`: experiment → list of `{uid, panel_id, name, width, height}`. E3b: rate, pods, p95.
E7: CPU limit / quota / threads, throughput. E8: the same per condition run. E5: accuracy and decisions per block.
E1/E2: cold start tables.
9.5 `capture.py --run-dir <dir>`: scale renderer to 1 and wait Ready; render every panel of the run's experiment
into `<dir>/grafana/*.png`; for every panel, read its PromQL from the dashboard ConfigMap JSON, substitute
Grafana variables (`$__range`, `$__rate_interval`, `$__interval`) and fetch `query_range` (step 10 s) into
`<dir>/grafana/*.csv`; scale renderer back to 0. `--snapshot`: `POST /api/v1/admin/tsdb/snapshot`,
`kubectl cp` the snapshot to `experiments/snapshots/<date>/` (gitignored; large).
✅ for one dry-run directory: PNGs open and show the right time range; CSVs have the same series as the panels;
a snapshot directory exists and a local `prometheus --storage.tsdb.path=<snapshot>` answers a query for that run.

## CP10: Campaign runner (`experiments/campaign.sh`)

10.1 Usage: `campaign.sh day1|day2|retry <step> [--dry]`. `--dry` = every experiment with 2 repetitions (or
the smallest meaningful size) for the rehearsal.
10.2 Preflight once per day: clean `git status`, HEAD is tag `measure-v1`, `experiments/warmup_gate.sh` passes,
CP0.4 memory headroom, renderer at 0 replicas.
10.3 Per step: check start conditions (zero predictor pods, no running training Job, nothing in queue
`eurosat-retrain`); run the `run_x.py` subcommand; on success `capture.py --run-dir`, `git add` the result
directory and commit `results: <step> <run_id>`; on failure log the step name and exit code to
`experiments/results/campaign-<day>.log` and continue with the next step.
10.4 Day 1 steps: `l1_image.sh setup` → E1 (L2, L1, L3 interleaved per repetition, batch 16; then batch 1 in L2
and L3 with 10 repetitions each) → E2 (L2, WARMPOD, L1) → `l1_image.sh teardown` → quick check (see 10.6) → E7 → E8 → E3b → capture
`--snapshot` → E3a (incl. control point).
Day 2 steps: warm-up gate → E5 (`--seeds 0,1,2`) → capture `--snapshot`.
10.5 Run as
`systemd-inhibit --what=sleep:idle:handle-lid-switch --why=thesis-campaign ./experiments/campaign.sh day1 2>&1 | tee ...`
inside `tmux`. Print this command in the script's usage text.
10.6 `experiments/quickcheck.py <run-dir>...`: one figure per experiment (latency ECDF for E1, phase bars for
E2, pods over time for E3b, job time per condition for E8) into `<run-dir>/quickcheck.png`, so that data can
be judged before continuing.
✅ `campaign.sh day1 --dry` and `day2 --dry` finish end-to-end, commit their dry-run directories (then delete
them in one commit) and leave the cluster at zero pods.

## CP11: Analysis (`analysis/` new)

One script per figure/table, all reading only `experiments/results/`, one shared matplotlib style, vector PDF.
Thesis language is English: titles, axes and captions in English.

| Output | From | Content |
|---|---|---|
| Fig. 1 | E1 | Stacked serving cold-start phases (medians) for L1, L2, L3 and deploy-time start; p95 whiskers |
| Fig. 2 | E1 | ECDF cold vs warm latency, batch 1 and 16, log x |
| Fig. 3 | E2 | Stacked training cold-start phases for L1, L2, warm pod; share of Job time |
| Fig. 4 | E2 | Histogram of KEDA polling wait vs U(0, 5 s), KS test |
| Tab. 1 | E1, E2 | r_serve vs r_train: median, p95, mean ± 95% CI |
| Fig. 5 | E3a | P_cold vs λW with Wilson intervals and the curve e^(−λW); control point marked |
| Fig. 6 | E3a, E3b | Two panels on a shared log λ axis: pods vs λ with the Little's-law staircase N(λ) = min(N_max, ⌈λS / (T·0.7)⌉); core·s per request for `minReplicas` 0 (measured) and 1 (computed) |
| Fig. 7 | E3b | Grafana capture: λ(t), pods, p95 over one run |
| Fig. 8 | E5 | Live accuracy per block, drift phases shaded, retrain/promotion markers, min–max band over 3 seeds |
| Tab. 2 | E5 | Detection delay, time to recovery, retrains, promotions/rollbacks, interventions, lost blocks |
| Fig. 9 | E6 | Speed-up S(n) vs ideal and Amdahl fit (exists: `x5_scaling.png`, restyle) |
| Fig. 10 | E7 | Grafana capture of the resize row |
| Fig. 11 | E8 | Job time vs reserved core·s per condition, median + p95 (Pareto), plus the static 1 CPU point from E6 |
| Tab. 3 | E8 | Job time, core·s, resizes, stop reason, final cores; Kruskal–Wallis + pairwise Mann–Whitney with Holm |
| Tab. 4 | all | Parameters: versions, Knative/KEDA settings, seeds, git SHA |

Statistics everywhere: median, p95, mean with 95% CI (t-interval or bootstrap, 10 000 resamples).
✅ `make figures` (or `python -m analysis`) regenerates every output from a clean checkout of the results.

## E8 forecast (compare the measurement with it in the thesis)

Estimated from the X5 curve and vresizer parameters (cooldown 120 s, `for: 30s`, step +1 core, `CPU_MAX` 4);
train phase = 4 epochs × ~1029 images ≈ 4 116 images.

| Condition | Cores | Train phase (est.) | Reserved core·s (est.) |
|---|---|---|---|
| S2 | 2 | ~470 s | ~940 |
| Smax | 4 | ~285 s | ~1 130 |
| C2 | 2 → 3 → 4 | ~340 s | ~1 050 |
| C1 | 1 → 2 → 3 → 4 | ~420 s | ~1 000 |
| static 1 CPU (from E6, not run) | 1 | ~855 s | ~855 |

Hypothesis H3 (thesis): C1 reaches `CPU_MAX` on its own and cuts the train phase by ~50% vs static 1 CPU;
against Smax it loses the ramp cost ≈ number of steps × cooldown; the VPA formula reproduces S2.

## Schedule

| When | Step | Time |
|---|---|---|
| Before (2–3 days) | CP0–CP10, rehearsal `--dry`, `git tag measure-v1` | – |
| Day 1 08:30 | preflight, warm-up gate | 15 min |
| 08:45 | E1 | ~1 h |
| 10:00 | E2 | ~1 h |
| 11:00 | quick check | 30 min |
| 11:30 | E7 | 15 min |
| 11:45 | E8 | ~2 h |
| 13:45 | E3b | ~2.3 h |
| 16:05 | capture + snapshot | 30 min |
| 16:35 | E3a (until ~21:15) | ~4.6 h |
| Day 2 08:30 | warm-up gate, E5 (3 seeds) | ~5 h |
| 13:30 | capture + snapshot | 30 min |
| 14:00–18:00 | buffer: re-run failed steps (`campaign.sh retry <step>`) | ≤ 4 h |
| After (~2 days) | CP11 analysis | – |

## Resolved questions (2026-11-08)

- **Q1** Batch 1 in E1: 10 repetitions per level for now; increase only if the CI is too wide.
- **Q2** E3b: 6 levels (`1/60, 0.1, 0.5, 1, 2, 3` req/s) instead of 8.
- **Q3** X4 of 2026-11-02 is dropped from the thesis; E5 re-runs the scenario with 3 seeds.
