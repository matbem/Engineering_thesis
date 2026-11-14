# Campaign runbook: how to run E1–E8 (docs/plan-campaign.md)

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
(e.g. 30 s → measure W with `run_x.py measure-w` after `set_isvc_annotations(window="30s")`). Decide, edit
`versions.env` if needed, then continue.

## 1. Every session

```bash
cd ~/Enigneering_thesis
tmux new -s campaign                      # or: tmux attach -t campaign
source scripts/dev-env.sh                 # port-forwards (Prometheus 9090, Grafana 3000, MLflow 5000, RabbitMQ, MinIO), AWS_*
```

Close the browser, IDE indexers etc.: the host had 5 GiB of swap in use. `campaign.sh` preflight warns about swap
and refuses to start with < 8.6 GiB free in the minikube container (`docker stats thesis`).

## 2. Rehearsal (`--dry`), then freeze the code

**Since measure-v2 (MLflow registry, `docs/plan-mlflow-registry.md`): bootstrap a champion first.** The ISVC must
serve a model registered in MLflow (`s3://mlflow/...`) before X1–X3, and the old `s3://models/...` state is not read
any more. Once, before the rehearsal (~12 min):

```bash
.venv/bin/python experiments/x4/reset_pipeline.py          # renames a leftover "eurosat" model, clears monitor state
.venv/bin/python experiments/driver.py --run-id bootstrap --blocks 0-0 --results-dir /tmp   # monitor publishes block_00
trainlog                                                    # dev-env helper: follow the bootstrap Job to the end
champion                                                    # dev-env helper: block_00 v1 acc … s3://mlflow/…
```

```bash
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=thesis-campaign \
  ./experiments/campaign.sh day1 --dry 2>&1 | tee -a experiments/results/campaign-day1-dry.tty.log    # ~1.5 h
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=thesis-campaign \
  ./experiments/campaign.sh day2 --dry 2>&1 | tee -a experiments/results/campaign-day2-dry.tty.log    # ~1 h
```

The dry run uses the smallest sizes (2 reps, E8 one Job per condition, E5 two seeds × 3 blocks) and commits each
result directory as `results: <step>-dry <run_id>` (uncommitted code and a missing tag are only warnings in --dry).
Things to look at, because this is where the rehearsal replaces checks that were not run during preparation:

| Step | Check | Where |
|---|---|---|
| e1 | L1 cold start much slower than L2; title shows `L1 pull med` of seconds and `L2 pull med 0.00` (an L1 rep with a pull < 1 s stops the run); no `ImagePullBackOff` | `quickcheck.png`, `samples.csv` `pull_s` |
| e2_l1 | `pull_s` of seconds in every row (trainer 1.6 GB) | `x2.csv` |
| e2_warmpod | `warmpod_check.json` → `keda_jobs_created: []` | result dir |
| e7 | feasible: `allocated_s`, `cgroup_s`, `threads_s` filled, `restarts` 0; infeasible: `pending_reason` Infeasible | `x6.csv` |
| e8 | **CP6 acceptance**: C2 and C1 rows: `resizes` ≥ 1, steps ~2–2.5 min apart in `cpu_timeline`, `stop_reason` `max`, `plateau` or `not_starved` (the alert stopped firing), `job_ok` 1; `EVAL_STATIC` back to 1 afterwards | `x7.csv`, `kubectl -n pipeline logs deploy/vresizer`, `kubectl -n pipeline get scaledjob eurosat-train -o yaml \| grep -A1 EVAL_STATIC` |
| e3b | Ready pods 0 → 3 → 0 | `quickcheck.png` |
| e3a | per-point cold counts in the title near exp(−λW); the burn-in response comes back before the next send | `quickcheck.png`, `samples.csv` |
| e5 | two seeds, 3 blocks each, `blocks.csv` `warning` empty, decisions present | `quickcheck.png`, `blocks.csv` |
| all | Grafana PNGs show the run (purple dashed lines = start/end annotations), no "No data" panel | `<run>/grafana/*.png` |

If the vresizer never resizes in e8 (C1/C2 stay at their start cores), check the alert first:
`kubectl -n pipeline logs deploy/vresizer | tail`, and the "TrainerCpuStarved alert state" panel (pipeline
dashboard, id 30). Fix before the real day 1; E8 is meaningless without resizes.

**Rehearsal of 2026-11-08 and its fixes.** The first day-1 rehearsal exited 0 everywhere but showed: L1 = L2
(the image was never really evicted), E8 stepping only every ~5 min, E3a counting the burn-in's cold start against
the next arrivals, stale Completed-pod limits on the trainer CPU panel, podwatch 404s. All fixed (`docs/versions.md`).
Re-run only the affected steps, in this order (each `retry` runs the preflight again, ~1.5 h in total):

```bash
for s in l1_setup e1 e2_l1 l1_teardown e8 e3a; do ./experiments/campaign.sh retry $s --dry; done
```

After a clean rehearsal remove the dry results in one commit, commit the code, tag:

```bash
git rm -r -q $(git log --format= --name-only --grep='^results: .*-dry ' | cut -d/ -f1-3 | sort -u)
git commit -m "Remove campaign rehearsal results"
git add -A && git commit -m "Measurement campaign: open-loop load, capture, campaign runner"   # review git status first
git tag measure-v2
```

From here on: **no code changes**. Any change → new tag (`measure-v3`, set `CODE_TAG` in `campaign.sh`) and a note in
`docs/versions.md`. (`measure-v1` = the first campaign, JSON lineage state in `s3://models/`.)

## 3. Day 1 (~8 h of measurement)

```bash
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=thesis-campaign \
  ./experiments/campaign.sh day1 2>&1 | tee -a experiments/results/campaign-day1.tty.log
```

Steps and rough durations (plan schedule, E3a with W = 4.5 s):

| Step | Command it runs | Time |
|---|---|---|
| preflight | clean git, code = tag `measure-v2` (result commits on top are fine), MLflow `/health`, memory, renderer at 0, `warmup_gate.sh` (incl. `deploy/mlflow` rolled out) | 5 min |
| `l1_setup` | `l1_image.sh setup` (registry on the node, workloads → `localhost:5000/…`) | 1 min |
| `e1` | `x1 --levels L2,L1,L3 --batch 16 --reps 20` (interleaved per rep) | ~1 h |
| `e1_b1` | `x1 --levels L2,L3 --batch 1 --reps 10` | ~20 min |
| `e2_l2`, `e2_warmpod`, `e2_l1` | `x2 --level … --reps 20` | ~1 h |
| `l1_teardown` | workloads back to `dev.local/…`, registry removed | 2 min |
| `quickcheck` | figures for the E1/E2 dirs (printed paths) | – |
| `e7` | `x6 --reps 1 --infeasible 1` | ~15 min |
| `e8` | `x7 --conditions S2,Smax,C1,C2 --reps 5` (interleaved) | ~2 h |
| `e3b` | `x3b --runs 3` (levels 1/60 … 3 req/s, 240 s each, up and down) | ~2.3 h |
| `snapshot` | `capture.py --snapshot` → `experiments/snapshots/<date>/` (~1.2 GB, gitignored) + `<name>-mlflow.db` (SQLite backup: runs, registry; `minikube delete` destroys the PVC) | 2 min |
| `e3a` | `x3a --w-s 4.5 --control-point 1 --w-control-s 57.5` | ~1.6 h |

While it runs: Grafana http://localhost:3000 → dashboards "Thesis: serving", "Thesis: reserved vs used
resources", "EuroSAT CT/CD pipeline". The step log is `experiments/results/campaign-day1.log`.

**Quick check (after E2, ~11:00).** The script writes `quickcheck.png` into each E1/E2 directory and goes on.
Open them; if something is wrong (cold L1 ≈ L2, failed requests, WARMPOD created Jobs), press Ctrl-C, fix, and
continue with single steps: `./experiments/campaign.sh retry e7`, `retry e8`, …

## 4. Day 2 (~5 h)

```bash
source scripts/dev-env.sh
systemd-inhibit --what=sleep:idle:handle-lid-switch --why=thesis-campaign \
  ./experiments/campaign.sh day2 2>&1 | tee -a experiments/results/campaign-day2.tty.log
```

`e5` = `x4 --seeds 0,1,2` (each seed resets the lineage and runs blocks 0–20 through the driver), then a snapshot.
After each seed `reset_pipeline.py --archive <run>/lineage --name eurosat-<run id>` writes `versions.json`,
`training_runs.csv`, `decisions.csv`, `monitor_state.json` and renames the registered model, so every seed's lineage
stays browsable in the MLflow UI (Models → `eurosat-x4-seed…`); the next seed recreates `eurosat` at version 1.
A host sleep or a stalled block is written to `blocks.csv` (`warning`) and the log, not aborted: if a seed has
a warning, re-run that seed in the buffer (`.venv/bin/python experiments/run_x.py x4 --seeds 1`, then
`capture.py --run-dir …` and commit by hand).

## 5. When a step fails

- The log line `FAILED <step>: exit N` names it; the script continues with the next step.
- Look at the tail of `experiments/results/campaign-<day>.log`, fix the cause, then
  `./experiments/campaign.sh retry <step>` (preflight runs again, including the warm-up gate).
- A failed run leaves its partial directory uncommitted: delete it (`rm -r experiments/<xN>/results/<dir>`) before retrying.
- If an experiment died mid-way, the cluster may not be in its default state. `retry` checks idleness, but not the
  ISVC / ScaledJob settings. Restore them by hand if needed:
  `run_x.py serving-config` (target/window/maxReplicas, canary off), `minReplicas` 0,
  ScaledJob `BENCH_MAX_STEPS=0`, `SKIP_DEPLOY=0`, `EVAL_STATIC=1`, CPU 2 / 5Gi, label `thesis.agh/vresize: "on"`
  (`kubectl -n pipeline get scaledjob eurosat-train -o yaml`). After an L1 failure: `experiments/l1_image.sh teardown`.
- MLflow down or unreachable: training Jobs fail and their message is redelivered, `/targets` answers 500 (never
  `no_champion`). `kubectl -n pipeline rollout status deploy/mlflow`, then `curl localhost:5000/health`. Which model
  serves: `champion` / `champion candidate` (dev-env helpers), or the MLflow UI → Models → `eurosat`.

## 6. Useful single commands

```bash
.venv/bin/python experiments/run_x.py idle-check                  # zero predictor pods, no Job, empty queue?
.venv/bin/python experiments/run_x.py measure-w --reps 3          # W at the current window
.venv/bin/python experiments/capture.py --run-dir <dir>           # (re)capture PNG + CSV of one run
.venv/bin/python experiments/capture.py --check --from-s 3600     # every panel query once: errors / no data
.venv/bin/python experiments/quickcheck.py <dir> [<dir> ...]
.venv/bin/python experiments/phases.py <dir>                      # cold-start phases (x1, x2, x4 dirs)
```
