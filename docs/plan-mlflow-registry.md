# Plan: MLflow as metadata store and model registry (replaces the JSON state in MinIO)

Implementation plan for Claude Code. Repo: `~/Enigneering_thesis`. Read this whole file first, then
`training/train.py`, `training/compare_and_deploy.py`, `monitor/app.py` and `docs/spikes.md` §0.2.
Work through the workstreams in order (ML0 → ML9). Each task lists files, the change and an acceptance
check (✅). Do not start a later workstream until the previous one's checks pass. Record spike results in
`docs/spikes.md`, versions in `versions.env` + `docs/versions.md`, as for the earlier plans.
Branch: `mlflow-registry` from the current HEAD, one commit per workstream, no push unless asked.

## 0. Context

Reference architecture (Luo 2023, Table 4.1, §4.4.3): MLflow Tracking is the metadata store, MLflow Model
Registry is the model registry, artifacts live in MinIO, KServe loads them through `storageUri`.

Today MLflow is deployed but optional. Wiring as found in the repo on 2026-11-14:

| Function | Current implementation | File |
|---|---|---|
| Model artifacts | `s3://models/<MODEL_PREFIX>/candidates/<block>-<ts>/{serve/model.onnx, train/state_dict.pt, metrics.json}` via boto3 | `training/train.py` `process()` |
| Which model is live | `champion.json`, `candidate.json` in `s3://models/<MODEL_PREFIX>/` | `training/compare_and_deploy.py` `read_*/write_*/clear_candidate` |
| Lineage / audit | `parent` field in `metrics.json`; `history.jsonl` (rewritten on every append) | `compare_and_deploy.append_history` |
| Run metadata | Job stdout JSON + Prometheus telemetry; MLflow run is best-effort (`log_mlflow`, skipped on any error, 1 retry / 10 s) | `train.py` `log_mlflow`, `05-scaledjob.yaml` |
| Monitor working state | `monitor_state.json`, `monitor/records/<block>/<seq>.json` in the same bucket/prefix | `monitor/app.py` |
| MLflow server | SQLite on a PVC, `--serve-artifacts --artifacts-destination=s3://mlflow/` (clients see `mlflow-artifacts:/`, unusable as `storageUri`) | `manifests/platform/mlflow.yaml` |
| Lineage reset between X4 seeds | downloads then deletes the JSON state files | `experiments/x4/reset_pipeline.py` |

Nothing in `experiments/` or `Results_analysis/` reads `history.jsonl`, `champion.json` or MLflow:
the analysis uses the driver's `decisions.jsonl`, `telemetry.jsonl` and Prometheus. Those stay as they are.

Goal: MLflow becomes the **only** store for run metadata, model artifacts, model versions, promotion state
and the decision log. MinIO keeps data blocks and the monitor's working state. Mateusz re-runs the whole
measurement campaign afterwards (tag `measure-v2`), so measured code paths may change, but see §2.

## 1. Decisions (locked)

| Topic | Decision |
|---|---|
| Dependency | MLflow is **required** on the training and promotion path. No best-effort fallback. A registry error fails the Job (message stays unacked) or the monitor request |
| Artifact access | Server runs `--no-serve-artifacts --default-artifact-root=s3://mlflow`. Clients write to MinIO directly (boto3 + `MLFLOW_S3_ENDPOINT_URL`), so `run.info.artifact_uri` is a real `s3://` URI and model bytes never pass through the MLflow pod |
| `storageUri` | `<run artifact_uri>/serve`, containing only `model.onnx` (`predictor/model.py` loads `{model_dir}/model.onnx`; the ServingRuntime does not change) |
| Model format | `mlflow.log_artifact` of the raw files. **Not** `mlflow.onnx.log_model`: it adds MLmodel/env files to the storage-initializer download and needs full `mlflow`, the images stay on `mlflow-skinny` |
| Registry | One registered model, name from `REGISTERED_MODEL` in `versions.env` (default `eurosat`). Aliases `champion` and `candidate` replace `champion.json` / `candidate.json` |
| Version tags | `block`, `storage_uri`, `artifact_root`, `parent_version`, `seed`, `static_test_accuracy`, `status` (`bootstrap` / `canary` / `promoted` / `rejected`), `decision.<field>` |
| Experiments | `eurosat-training` (one run per full Job) and `eurosat-decisions` (one run per promote/rollback, written by the monitor). New names: an experiment's artifact location is fixed at creation and the old `eurosat-resnet50` experiment is `mlflow-artifacts:/` |
| "Not found" vs outage | `registry.read_champion()` returns `None` **only** for the exact "alias / model does not exist" error codes recorded in ML0.2. Every other exception propagates. An unreachable MLflow must never look like "no champion" (the trainer would bootstrap from ImageNet and replace the champion) |
| Ordering | Unchanged rule: patch the InferenceService first, move the alias only after the patch succeeded |
| Lineage reset | `reset_pipeline.py` **renames** the registered model (`eurosat` → `eurosat-<x4 run id>`). Trainer and monitor keep the fixed name; the next bootstrap recreates it. Every seed's lineage stays browsable, nothing is deleted, no env patching or monitor restart |
| Bench Jobs | `BENCH_MAX_STEPS > 0` and `SKIP_DEPLOY=1` create **no** MLflow run and no version (as today), but resolve the champion through the registry like every Job |
| Telemetry | Phase names stay `load_data, train, export, evaluate, upload, deploy` (`phases.py`, dashboards and `make_analysis.py` depend on them) |
| Monitor state | `monitor_state.json` and `records/` stay in MinIO, moved to their own bucket `monitor` |
| Backend store | SQLite stays (two writers: one trainer Job at a time, one monitor). Luo's PostgreSQL is noted as a difference, not implemented |

Do NOT implement: PostgreSQL, MLflow model serving, Iter8, any change to the promotion rule (McNemar + SLO),
any change to KEDA/Knative settings, deletion of the old `s3://models/` objects or of old result directories.

## 2. Constraints

- Supervisor constraints from `docs/plan-online-eval.md` §2 and `docs/plan-vertical-resize.md` §2 all stay.
- Cold-start comparability: `import mlflow` moves to the top-level imports of `train.py` (so it is attributed
  to the measured `imports` phase, not hidden) and the champion lookup is one registry call inside `load_data`.
  Both happen in **every** Job, bench or full. The full-Job-only calls (start run, log, register) must sit
  inside `load_data` (run start) and `upload` / `deploy`, never between phases. Measure and report their cost (ML0.5).
- The trainer image must not gain packages (it already has `mlflow-skinny` and `boto3`): the L1/L2 image-pull
  levels of X1/X2 stay comparable with `measure-v1`.
- Pin one MLflow version for server and all clients (§ML8).

---

## ML0: Verification spikes (do first, results in `docs/spikes.md`, new section "MLflow registry")

0.1 **Server flags.** Apply the new args (ML1) on the running cluster. ✅ old runs still listed; a new experiment
has `artifact_location` starting `s3://mlflow/`; from a pod with `minio-creds` + `MLFLOW_S3_ENDPOINT_URL`,
`mlflow.log_artifact` writes the object to MinIO (`mc ls local/mlflow/...`) with the MLflow pod's logs showing no upload.

0.2 **Registry API on the pinned version.** `create_registered_model`, then
`create_model_version(name, source="s3://mlflow/<exp>/<run>/artifacts/serve", run_id=..., tags=..., await_creation_for=0)`.
✅ accepted, `mv.source` is the unchanged `s3://` URI. Set / read / delete an alias. Record the exact
`MlflowException.error_code` for (a) alias missing on an existing model, (b) registered model missing. These two
codes are the only ones `registry.py` may map to `None`.

0.3 **KServe pulls from the MLflow bucket.** `run_x.py serving-config --storage-uri <uri from 0.2>`.
✅ revision Ready, `/mnt/models` contains exactly `model.onnx`, a predict call answers 200. (SA `kserve-minio`
is bucket-agnostic, expected to work unchanged.)

0.4 **Rename.** `rename_registered_model("eurosat", "eurosat-spike")`. ✅ versions, tags and aliases follow the new
name; `eurosat` can be created again and starts at version 1.

0.5 **Cost and skinny coverage.** In the trainer image: time `import mlflow` (cold page cache, 5 reps) and one
`get_model_version_by_alias` in-cluster. Check `mlflow.log_input(mlflow.data.from_numpy(...))` works with
`mlflow-skinny` (no pandas). ✅ numbers recorded (they go into the methodology chapter). If `log_input` fails,
fall back to tags `data_uri` + `n_train` and note it.

0.6 **Monitor memory.** `kubectl top pod` for the monitor with `mlflow` imported. ✅ new limit chosen (today 256Mi; expect 512Mi).

0.7 **SQLite backup.** `kubectl -n pipeline exec deploy/mlflow -- python -c "import sqlite3; s=sqlite3.connect('/data/mlflow.db'); d=sqlite3.connect('/tmp/b.db'); s.backup(d)"`
then `kubectl exec ... -- cat /tmp/b.db > mlflow.db`. ✅ the copy opens locally and lists the experiments.

Stop and report to Mateusz if 0.2, 0.3 or 0.4 fail: the design depends on them.

## ML1: MLflow server and MinIO (`manifests/platform/mlflow.yaml`, `cluster/07-mlflow.sh`, `cluster/06-minio.sh`, `versions.env`)

1.1 `mlflow.yaml` args: replace `--artifacts-destination=s3://mlflow/` and `--serve-artifacts` with
`--default-artifact-root=s3://mlflow` and `--no-serve-artifacts`. Keep `envFrom minio-creds` and boto3 in
`cluster/mlflow/Dockerfile` (the UI lists artifacts from S3); fix the comments in the manifest, the Dockerfile and
`07-mlflow.sh` (they say training pods never talk to S3 directly; now they do).

1.2 `versions.env`: `MINIO_BUCKETS="datasets mlflow monitor"`. `reports` is referenced nowhere; `models` is used
today but was created by hand (it is not in the list). Create `monitor` on the running cluster (`mc mb`), leave
the old `models` bucket untouched as the archive of `measure-v1`.

1.3 `versions.env`: replace `MODEL_PREFIX=eurosat-resnet50-online` with `REGISTERED_MODEL=eurosat` (keep the
comment's meaning: new architecture = new name). Update every reader: `scripts/dev-env.sh` (sed + helpers, ML6),
`experiments/x4/reset_pipeline.py` (`model_prefix()`).

✅ `cluster/deploy-all.sh --only 06 07` is idempotent on the live cluster; `99-verify.sh` passes.

## ML2: `training/registry.py` (new) and `training/compare_and_deploy.py`

2.1 New `training/registry.py`, the only module that talks to the Model Registry. API:

```python
NAME = os.getenv("REGISTERED_MODEL", "eurosat")
read_champion() -> dict | None        # alias "champion"
read_candidate() -> dict | None       # alias "candidate"
register(run, block, parent, **tags) -> dict      # create model (if missing) + version, status tag unset
set_champion(m, status)               # alias champion -> m; status "bootstrap" or "promoted"
set_candidate(m)                      # alias candidate -> m; status "canary"
clear_candidate()                     # delete alias, idempotent
tag_decision(m, status, **decision)   # status + decision.* tags on the version
log_decision(cand, champ, promoted, **details)    # one run in eurosat-decisions; best-effort, logs on failure
s3_parts(uri) -> (bucket, key)
```

Model dict (replaces today's `cand` / `champion` dicts, keep the keys other code reads):
`{"version", "run_id", "block", "uri" (= storage_uri), "artifact_root", "static_test_accuracy"}`.
Not-found handling per §1 using the codes from ML0.2. `log_decision` tags: `promoted`, `candidate_version`,
`candidate_run_id`, `champion_version`, `evaluated_on`; metrics: `b`, `c`, `p`, `pairs`, `candidate_acc`,
`champion_acc`, `candidate_p95_ms`. Version tags are authoritative; the decision run is the readable log.

2.2 `compare_and_deploy.py`: delete `_read_json`, `read_*`, `write_*`, `clear_candidate`, `append_history` and the
`s3, bucket, prefix` parameters. Keep all InferenceService code unchanged (`ANNOTATIONS`, `isvc_manifest`, `_patch`,
`predictor_status`, `tag_urls`, `candidate_ready`). New signatures, same order of effects as today:

- `deploy_canary(cand)`: `champ = registry.read_champion()` → patch/create ISVC → `set_champion(cand, "bootstrap")` or `set_candidate(cand)` → returns `"bootstrap"` / `"canary"`.
- `promote(cand, **decision)`: `_patch(None)` → `set_champion(cand, "promoted")` → `clear_candidate()` → `tag_decision`.
- `rollback(cand, **decision)`: `_patch(0)` → `clear_candidate()` → `tag_decision(cand, "rejected", ...)`.

Update the module docstring (state lives in the registry; `champion` alias is the source of truth, spikes §0.2 still explains why not the ISVC spec).

✅ `tests/test_registry.py` (new, `MlflowClient` replaced by an in-memory fake in `conftest.py`): bootstrap, canary,
promote, rollback, alias-missing → `None`, connection error → raises. `tests/test_compare_and_deploy.py` ported:
same patch-body assertions, state assertions now against the fake registry; add "patch raises → no alias moved".

## ML3: Trainer (`training/train.py`, `training/telemetry.py`, `training/Dockerfile`, `manifests/eurosat/05-scaledjob.yaml`)

3.1 `import mlflow` and `import registry` in the top import block (before `T_IMPORTS_DONE`).

3.2 `process()`:
- `load_data`: after the data, `champion = registry.read_champion()`; fetch `<artifact_root>/train/state_dict.pt`
  with the existing boto3 client (`registry.s3_parts`), in memory as today. Then, full Jobs only:
  `mlflow.set_experiment(...)`, `mlflow.start_run(run_name=block)`, `log_params` (as today + `seed`, `torch_threads`,
  `parent_version`), `log_input` for the block (per ML0.5).
- `train`: at each epoch end, if a run is active, `mlflow.log_metrics({"train_loss", "train_accuracy"}, step=epoch)`.
- `evaluate`: `static_test_accuracy` as a metric.
- `upload`: `mlflow.log_artifact(model.onnx, "serve")`, `mlflow.log_artifact(state_dict.pt, "train")`,
  `cand = registry.register(run, block, champion, ...)`. No more `metrics.json`, no boto3 upload, no `MODEL_BUCKET`/`MODEL_PREFIX`.
- `deploy`: `compare_and_deploy.deploy_canary(cand)`; then tag the run `role`, `model_version`.
- Run status: explicit `try/finally` → `mlflow.end_run("FINISHED" | "FAILED")`. All of `process()` runs in one
  thread, which is required: the fluent active run is thread-local.
- After the last phase: log the phase durations as metrics `phase_<name>_s` (add a small `telemetry.durations()`
  accessor; do not change the Prometheus metrics or the JSON lines).

3.3 Delete: `log_mlflow`, `MODEL_BUCKET`, `MODEL_PREFIX`, the old MinIO-event branch of `parse_message` and
`import urllib.parse` (every publisher sends `block_key`: `monitor.publish_retrain`, `experiments/core.rabbit_publish`).
`already_deployed()` uses `registry.read_champion/read_candidate`.

3.4 `05-scaledjob.yaml`: remove `MODEL_PREFIX`; add `REGISTERED_MODEL`; `MLFLOW_EXPERIMENT_NAME=eurosat-training`;
`MLFLOW_HTTP_REQUEST_MAX_RETRIES=3`, `MLFLOW_HTTP_REQUEST_TIMEOUT=30` (replace the fail-fast comment);
`MLFLOW_S3_ENDPOINT_URL` explicit (today it only arrives through `envFrom minio-creds`); fix the comments that
mention `champion.json`. `training/Dockerfile`: `COPY ... registry.py`, MLflow pin from ML8; add no packages.

3.5 `TRAINER_IMAGE` tag → `0.8` in `versions.env`.

✅ unit tests green; on the cluster one full Job on `block_00` after a reset: run FINISHED in `eurosat-training` with
params, per-epoch metrics, phase metrics, two artifacts; registered model `eurosat` v1 with alias `champion`,
status `bootstrap`; ISVC Ready on the `s3://mlflow/...` URI. A bench Job (`BENCH_MAX_STEPS=1`) creates no run and no version.

## ML4: Monitor (`monitor/app.py`, `monitor/Dockerfile`, `manifests/eurosat/06-monitor.yaml`)

4.1 `read_models()` → `registry.read_champion()/read_candidate()`; `decide()` → `cd.promote(cand, **details)` /
`cd.rollback(cand, **details)` then `registry.log_decision(...)`. Decision logic untouched.

4.2 State: `MODEL_BUCKET`/`MODEL_PREFIX` → `STATE_BUCKET=monitor`, keys `<REGISTERED_MODEL>/monitor_state.json`
and `<REGISTERED_MODEL>/records/...`. Update the module docstring.

4.3 `monitor/Dockerfile`: add `mlflow-skinny` (pin from ML8), `COPY training/registry.py`. `scripts/dev-env.sh`
build context tar gains `training/registry.py`. `06-monitor.yaml`: `MLFLOW_TRACKING_URI`, retries/timeout as the
trainer, `REGISTERED_MODEL`, `STATE_BUCKET`, memory limit from ML0.6. `MONITOR_IMAGE` tag → `0.5`.

✅ `tests/test_monitor.py` ported (fake registry instead of `cd.write_champion(s3, ...)`), all existing cases kept.
On the cluster: `/targets` answers with champion only, then with both after a canary.

## ML5: Experiment tooling (`experiments/x4/reset_pipeline.py`, `experiments/x4/run.py`, `experiments/campaign.sh`, `experiments/warmup_gate.sh`, `experiments/capture.py`)

5.1 `reset_pipeline.py`: purge the queue (unchanged); with `--archive DIR --name NAME`: write `versions.json`
(all versions with tags and aliases), `training_runs.csv` (runs of those versions), `decisions.csv` (runs of
`eurosat-decisions` whose `candidate_run_id` is among them) and `monitor_state.json` into `DIR`; then rename the
registered model to `NAME`. Without `--archive`: rename to `eurosat-discarded-<timestamp>` if it has versions.
Always delete the monitor state + records of the current name. `x4/run.py` passes `--name eurosat-<run_id>`.

5.2 `campaign.sh` preflight: check the MLflow port-forward (5000) and `GET /health`; make the tag a variable and
set it to `measure-v2`. `warmup_gate.sh`: fail if `deploy/mlflow` is not rolled out.

5.3 Snapshot step: add the SQLite backup from ML0.7 to `capture.py --snapshot` (file next to the existing snapshot
output). `minikube delete` destroys the PVC, so this is the only copy of runs and registry.

✅ `campaign.sh day2 --dry` (`x4 --seeds 0,1 --blocks 0-2`) passes: two archived lineages under `x4-*/lineage/`,
two renamed registered models in the UI, `eurosat` recreated by the second seed, snapshot contains `mlflow.db`.

## ML6: Developer environment (`scripts/dev-env.sh`)

6.1 sed rule `MODEL_PREFIX` → `REGISTERED_MODEL`. 6.2 `champion()` helper and the summary line read the alias
from the registry (`GET /api/2.0/mlflow/registered-models/alias?name=...&alias=champion`), not `mc cat`.
6.3 Keep the `MLFLOW_TRACKING_URI` / `MLFLOW_S3_ENDPOINT_URL` exports (now used by `reset_pipeline.py`).

✅ `source scripts/dev-env.sh` prints the champion block and version; re-sourcing is a no-op.

## ML7: Acceptance on the cluster

7.1 Full loop: reset, `driver.py --blocks 0-5`. ✅ at least one canary, decisions in `eurosat-decisions` match the
driver's `decisions.jsonl` one to one; `parent_version` chain is unbroken; rejected versions carry `status=rejected`.
7.2 Rollback then new candidate (repeat `accept-rollback`): ✅ the next canary splits against the champion version.
7.3 MLflow outage: `kubectl -n pipeline scale deploy/mlflow --replicas=0`, publish one retrain message.
✅ the Job fails within ~1 min, the message is redelivered, `champion` alias and ISVC unchanged; after scaling back
to 1 the next Job succeeds. `/targets` returns an error (not `no_champion`) while MLflow is down.
7.4 Redelivery after deploy: kill the trainer pod between `deploy` and ack. ✅ the next Job acks without retraining.
7.5 `pytest` green, `ruff` clean.

## ML8: Dependency cleanup (verified against the repo; re-check each item before deleting)

| Item | Finding | Action |
|---|---|---|
| MLflow versions | server `v3.16.1` (`versions.env`), trainer image `mlflow-skinny==3.17.2`, `pyproject.toml` `3.16.0` | one version everywhere: clients = server version; record in `docs/versions.md` |
| `pyproject.toml` `loguru`, `pyarrow` | imported nowhere | remove |
| `pyproject.toml` `uvicorn` | only an image ENTRYPOINT, never imported on the host | remove from host deps |
| `pyproject.toml` `[project.scripts]` + `[build-system]` | points at a package `enigneering_thesis` that does not exist | remove both, set `[tool.uv] package = false`; ✅ `uv sync` works |
| torch / torchvision / onnx / onnxruntime | used on the host (`calibrate_drift.py`, tests) but not declared | declare in a dependency group `train` with the image's pins |
| `dockerignore` (repo root, no leading dot) | never read by Docker; builds use `training/`, `predictor/`, `vresizer/` or a tar context | delete |
| `minio-creds` in namespace `models` | KServe reads `minio-s3` (`sync-minio-secret.sh`); verify no pod mounts it | drop the `models` iteration in `06-minio.sh` |
| `minio-creds` keys `S3_ENDPOINT`, `S3_USE_HTTPS`, `S3_VERIFY_SSL` | trainer/monitor override `S3_ENDPOINT` explicitly; the other two are read by nothing | remove; keep `AWS_*` and `MLFLOW_S3_ENDPOINT_URL` |
| Bucket `reports` | unreferenced | removed from `MINIO_BUCKETS` (ML1.2) |
| `train.py` MinIO-event message format | no publisher uses it | removed (ML3.3) |
| `manifests/eurosat/01-kserve-minio.yaml` comment | says `s3://models/...` | → `s3://mlflow/...` |
| `.git/config` submodule `third_party/Kronos` + `.git/modules/third_party` | leftover of the dropped stock approach, no `.gitmodules`, no working tree | ask Mateusz before removing |
| `docs/campaign-runbook.md` §5, `docs/cluster-runbook.md` | mention JSON state / old env names | update with ML5/ML6 |

Leave alone: RabbitMQ, the `datasets` bucket, `boto3` in trainer and monitor (data blocks, state, MLflow's S3
artifact client), `kubernetes`, `pika`, the old `eurosat-resnet50` MLflow experiment, `s3://models/`.

✅ `grep -rn "champion.json\|candidate.json\|history.jsonl\|MODEL_PREFIX\|MODEL_BUCKET\|log_mlflow" --include=*.py --include=*.sh --include=*.yaml --include=*.env .`
returns nothing outside `docs/` and old result directories.

## ML9: Docs and hand-over

9.1 `docs/versions.md`: MLflow row (version, flags, SQLite, direct S3 artifacts). 9.2 `docs/plan-online-eval.md`:
one line at the top of WS3/WS4 saying state storage is superseded by this plan. 9.3 `docs/campaign-runbook.md`:
before day 1 bootstrap a champion (`reset_pipeline.py`, `driver.py --blocks 0-0`), because the ISVC must point at
an `s3://mlflow/...` model before X1–X3; tag `measure-v2` after the rehearsal. 9.4 Notes for the thesis text
(no thesis edits here):

- Same roles as Luo: Tracking = metadata store, Registry = model registry, MinIO = artifact store, KServe via `storageUri`.
- Differences to state: SQLite instead of PostgreSQL; raw ONNX artifact instead of an MLflow model flavour;
  promotion state and the decision record live in the registry (aliases + tags), where Luo keeps them in Iter8 and
  the Model Comparison Runner; data blocks are logged as run inputs.
- Methodology: MLflow is on the measured path. Report the per-Job overhead from ML0.5 and that bench Jobs differ
  from full Jobs only by the run/registration calls inside `load_data`, `upload` and `deploy`.
- `Results_analysis/make_analysis.py` has hard-coded `measure-v1` run directories (`RUN_X4` etc.): update after the new campaign.

## Suggested order / milestones

1. ML0 spikes (half a day) → report. 2. ML1–ML4 with unit tests (one day). 3. ML5–ML6, then ML7 on the cluster.
4. ML8–ML9. 5. Mateusz: rehearsal (`campaign.sh day1 --dry`, `day2 --dry`), tag `measure-v2`, re-run the campaign.

---

## Status 2026-11-14 (implemented; evidence in `docs/spikes.md` "MLflow registry spikes" and "ML3 / ML7")

Deviations from the plan: MLflow pinned to **3.17.2** everywhere (not 3.16.x): the trainer image already had
`mlflow-skinny==3.17.2`, so its pip layers stay byte-identical to 0.7; server upgraded with an `mlflow db upgrade`
initContainer. Run inputs use `MlflowClient.log_inputs` with a `Dataset` entity (`mlflow.data` needs pandas).
"Alias missing" is the generic `INVALID_PARAMETER_VALUE`, so it is matched on code **and** message.
Work was committed on `measurement-campaign` (not a new branch), one commit per workstream.

Numbers for the thesis text (9.4):

- Per-Job MLflow overhead on the measured path: `import mlflow` +0.62 s in the `imports` phase of every Job (5 reps,
  0.59–0.64 s); champion alias lookup ~15 ms; full Jobs only: run start + params + input inside `load_data`, two
  artifacts + version in `upload` (0.8–0.9 s total phase), alias move in `deploy` (0.44–0.5 s total phase).
- An MLflow outage fails a training Job in ~40 s and the message is redelivered; the monitor answers 500.
- Open: promotion was not observed on the cluster during acceptance (only rollbacks; SLO breaches on a swapping host).
- Open: `campaign.sh day2 --dry` end to end (failed on the driver's 900 s quiescence timeout while a bootstrap Job
  trained for ~25 min under swap); its parts were verified separately (spikes.md ML5).

Left for Mateusz: rehearsal (`campaign.sh day1 --dry`, `day2 --dry`), bootstrap of a champion before day 1
(`campaign-runbook.md` §2), tag `measure-v2`, campaign; `Results_analysis/make_analysis.py` run directories;
and the driver's `--quiescence-timeout-s` (900 s) is shorter than the Job's `activeDeadlineSeconds` (1800 s).
Removed 2026-11-15 on Mateusz's go: Kronos submodule leftovers (`.git/config`, `.git/modules/third_party`, local
master = origin/master), `models/minio-creds`, the test registered models and the `spike-registry` experiment.
