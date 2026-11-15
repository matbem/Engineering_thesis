# Experiment runbook: how to run X1–X7

**Since 2026-11-15 every experiment has its own entrypoint, `experiments/xN/run.py`** (shared lifecycle in
`experiments/lib/gateway.py`). `campaign.sh`, `run_x.py`, the `measure-v*` code tag check and the X2 WARMPOD level are
gone; `docs/plan-campaign.md` describes the old shared campaign.

Prepared 2026-11-08. Everything up to the rehearsal is in place (CP0–CP10, spike results in `docs/spikes.md`
"Measurement campaign spikes"). This file is the operator's checklist: what to run, what to look at, what to do
when a step fails. CP11 (analysis) comes after the measurements.

## 0. Before the rehearsal: one decision

**E3a W.** The plan assumed W ≈ 36 s (6 s window + 30 s grace). Measured: **W = 4.5 s** at window 6s and
**57.5 s** at 60s (the grace period is only the pod's drain, `spikes.md` CP0.2). With W = 4.5 s the λW points
mean 0.056–0.89 req/s, and the service time (~1 s warm, ~5 s cold) is no longer small next to W, so the
measured P_cold will sit below e^(−λW). E3a then takes ~1.6 h instead of ~4.6 h. `versions.env` currently has
`E3A_W_S=4.5`, `E3A_W_CONTROL_S=57.5` (the plan's design with the measured W). Options if that is not what
you want: swap the roles (60 s as the main window, ~7.4 h, too long for day 1), or an intermediate window
(e.g. 30 s → measure W with `experiments/x3a/measure_w.py` after `set_isvc_annotations(window="30s")`). Decide, edit
`versions.env` if needed, then continue.

## 1. Every session

```bash
cd ~/Enigneering_thesis
tmux new -s campaign                      # or: tmux attach -t campaign
source scripts/dev-env.sh                 # port-forwards (Prometheus 9090, Grafana 3000, MLflow 5000, RabbitMQ, MinIO), AWS_*
```

Close the browser, IDE indexers etc.: the host had 5 GiB of swap in use. The gateway's preflight warns about swap
and refuses to start with < 8.6 GiB free in the minikube container (`docker stats thesis`).

## 2. Once: bootstrap a champion

**Since measure-v2 (MLflow registry, `docs/plan-mlflow-registry.md`): bootstrap a champion first.** The ISVC must
serve a model registered in MLflow (`s3://mlflow/...`) before X1–X3, and the old `s3://models/...` state is not read
any more. Once, before the rehearsal (~12 min):

```bash
.venv/bin/python experiments/x4/reset_pipeline.py          # renames a leftover "eurosat" model, clears monitor state
.venv/bin/python experiments/x4/driver.py --run-id bootstrap --blocks 0-0 --results-dir /tmp   # monitor publishes block_00
trainlog                                                    # dev-env helper: follow the bootstrap Job to the end
champion                                                    # dev-env helper: block_00 v1 acc … s3://mlflow/…
```

## 3. Running an experiment

```bash
.venv/bin/python experiments/x1/run.py --dry      # rehearsal: smallest sizes, nothing committed
.venv/bin/python experiments/x1/run.py            # full size
# long runs: systemd-inhibit --what=sleep:idle:handle-lid-switch --why=thesis .venv/bin/python experiments/x3b/run.py
```

Every `run.py` does the same things in the same order (`gateway.py`):

1. **Preflight**: kubectl context, port-forwards, MLflow `/health`, `AWS_*`, Grafana token, node memory, renderer at 0.
   A full run needs a clean `git status` (results are committed against that code); `--dry` and `--no-commit` only warn.
2. **Baseline**: the ScaledJob (`BENCH_MAX_STEPS` 0, `SKIP_DEPLOY` 0, `EVAL_STATIC` 1, `TORCH_THREADS` auto, `SEED` 0,
   CPU 2 / 5Gi, vresize label on) and the ISVC (`minReplicas` 0, `maxReplicas` / target / window from `versions.env`,
   no canary) are reset to their defaults, and whatever had to be reset is logged. A champion must exist in MLflow
   (except for x4): **x4 archives its lineage after each seed, so bootstrap a champion (section 2) after x4 and
   before any other experiment.** The baseline runs again after every run, also a failed one.
3. **Warm-up**: images on the node, one throwaway request and bench Job, wait for zero pods (`--no-warmup` skips it).
4. **Idle check**: zero predictor pods, no training Job, empty retrain queue.
5. **Measurement**. X1 and X2 set up the L1 registry before and tear it down after, also when the run fails.
6. **Per result directory**: `phases.csv` (x1, x2, x4), Grafana panels (`--no-capture` skips), `quickcheck.png`,
   then `git commit -m "results: xN <run id>"` (`--no-commit` skips; never in `--dry` or after a failure).

The log of every invocation is appended to `experiments/xN/results/gateway.log`.

| Entrypoint | Defaults (full size) | `--dry` | Time |
|---|---|---|---|
| `x1/run.py` | levels L2,L1,L3 interleaved, 1 image per request, 20 reps, 1 warm request after each cold / first one | 2 reps | ~1 h |
| `x2/run.py` | levels L2,L1 interleaved, 20 reps | 2 reps | ~45 min |
| `x3b/run.py` | 3 runs, 1/60 … 3 req/s, 240 s per level, up and down | 1 run, 30 s per level | ~2.3 h |
| `x4/run.py` | seeds 0,1,2, blocks 0–20 | seeds 0,1, blocks 0–2 | ~3.5 h |
| `x5/run.py` | cores 1,2,3,4,6,8, 5 reps | cores 2,4, 1 rep | ~1 h |
| `x6/run.py` | 1 feasible + 1 infeasible resize | same | ~15 min |
| `x7/run.py` | S2,Smax,C1,C2, 5 reps | 1 rep | ~2 h |
| `x3a/run.py` | parked (not part of the current set); W from `versions.env` | λW 1,4, n 3 | ~1.6 h |

N = 20 repetitions (`N_PROBES` in `lib/core.py`) applies to X1 and X2 only.

What to look at after each run:

| Run | Check | Where |
|---|---|---|
| x1 | L1 cold much slower than L2; title shows `L1 pull med` of seconds and `L2 pull med 0.00` (an L1 rep with a pull < 1 s stops the run); 20 rows per level in `phases.csv`, `image_pull` > 0 only for L1 | `quickcheck.png`, `phases.png`, `phases.csv` |
| x2 | `pull_s` of seconds in every L1 row, 0 in every L2 row; one box per phase and level | `x2.csv`, `quickcheck.png`, `phases.csv` |
| x3b | Ready pods 0 → 3 → 0 | `quickcheck.png` |
| x4 | `blocks.csv` `warning` empty; **the haze retrain fires on block 9 or 10 and blocks 12–13 are back near the clean accuracy** (schedule of 2026-11-15, `data/drift_schedule.yaml`) | `quickcheck.png`, `decisions.jsonl` |
| x6 | feasible: `allocated_s`, `cgroup_s`, `threads_s` filled, `restarts` 0; infeasible: `pending_reason` Infeasible | `x6.csv` |
| x7 | C2 and C1 rows: `resizes` ≥ 1, `stop_reason` `max`, `plateau` or `not_starved`, `job_ok` 1 | `x7.csv` |

X4: after each seed `reset_pipeline.py --archive <run>/lineage --name eurosat-<run id>` writes `versions.json`,
`training_runs.csv`, `decisions.csv`, `monitor_state.json` and renames the registered model, so every seed's lineage
stays browsable in the MLflow UI (Models → `eurosat-x4-seed…`); the next seed recreates `eurosat` at version 1.
A host sleep or a stalled block is written to `blocks.csv` (`warning`), not aborted: re-run that seed
(`experiments/x4/run.py --seeds 1`). The blocks in `data/eurosat/` must match `data/drift_schedule.yaml`:
after editing the schedule run `.venv/bin/python data/make_blocks_images.py`.

End of a measurement day: `.venv/bin/python experiments/lib/capture.py --snapshot` → `experiments/snapshots/<date>/`
(~1.2 GB, gitignored) + `<name>-mlflow.db` (`minikube delete` destroys the PVC).

## 4. When a run fails

- The gateway logs `FAILED xN after … s`, still tears the L1 registry down and writes `phases.csv` / `quickcheck.png`
  for what was measured, commits nothing and exits non-zero.
- A failed run leaves its partial directory uncommitted: delete it (`rm -r experiments/<xN>/results/<dir>`) before retrying.
- If an experiment died mid-way, the next run's baseline resets the ISVC / ScaledJob settings and logs them
  (`experiments/lib/gateway.py baseline` does it alone). By hand, if needed:
  `experiments/lib/gateway.py serving-config` (target/window/maxReplicas, canary off), `minReplicas` 0,
  ScaledJob `BENCH_MAX_STEPS=0`, `SKIP_DEPLOY=0`, `EVAL_STATIC=1`, CPU 2 / 5Gi, label `thesis.agh/vresize: "on"`
  (`kubectl -n pipeline get scaledjob eurosat-train -o yaml`). If the L1 teardown itself failed: `experiments/lib/l1_image.sh teardown`.
- MLflow down or unreachable: training Jobs fail and their message is redelivered, `/targets` answers 500 (never
  `no_champion`). `kubectl -n pipeline rollout status deploy/mlflow`, then `curl localhost:5000/health`. Which model
  serves: `champion` / `champion candidate` (dev-env helpers), or the MLflow UI → Models → `eurosat`.

## 5. Useful single commands

```bash
.venv/bin/python experiments/lib/gateway.py preflight                 # the checks alone
.venv/bin/python experiments/lib/gateway.py idle-check                # zero predictor pods, no Job, empty queue?
.venv/bin/python experiments/lib/gateway.py serving-config            # ISVC back to the versions.env settings
.venv/bin/python experiments/x3a/measure_w.py --reps 3                # W at the current window
.venv/bin/python experiments/lib/capture.py --run-dir <dir>           # (re)capture PNG + CSV of one run
.venv/bin/python experiments/lib/capture.py --check --from-s 3600     # every panel query once: errors / no data
.venv/bin/python experiments/lib/quickcheck.py <dir> [<dir> ...]
.venv/bin/python experiments/lib/phases.py <dir>                      # cold-start phases (x1, x2, x4 dirs)
```
