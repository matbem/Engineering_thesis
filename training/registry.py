"""MLflow Model Registry: the only store of model versions, promotion state and the decision log.

One registered model (REGISTERED_MODEL, default "eurosat"). Alias "champion" names the version that serves,
alias "candidate" the version in canary (they replace the JSON state files of measure-v1). Every version carries the
tags block, storage_uri (= its KServe storageUri), artifact_root, parent_version, seed, static_test_accuracy,
status (bootstrap / canary / promoted / rejected) and decision.<field> after the monitor's decision.

A registry error always propagates: an unreachable MLflow must never look like "no champion" (the trainer would
bootstrap from ImageNet weights and replace the champion). Only the two "does not exist" errors recorded in
docs/spikes.md ML0.2 map to None. The one exception is log_decision: the decision run is a readable log, the
version tags written by tag_decision are authoritative.

The client API is used, not the fluent one: the monitor calls this module from FastAPI worker threads.
"""
import json
import os
import time

from mlflow import MlflowClient
from mlflow.entities import Metric, RunTag
from mlflow.exceptions import MlflowException

NAME = os.getenv("REGISTERED_MODEL", "eurosat")
DECISIONS_EXPERIMENT = os.getenv("MLFLOW_DECISIONS_EXPERIMENT", "eurosat-decisions")
CHAMPION, CANDIDATE = "champion", "candidate"

_client = None


def client():
    global _client
    if _client is None:
        # Without a tracking URI MLflow falls back to a local ./mlruns store: an empty registry = "no champion".
        if not os.getenv("MLFLOW_TRACKING_URI"):
            raise RuntimeError("MLFLOW_TRACKING_URI is not set")
        _client = MlflowClient()
    return _client


def _not_found(e, alias):
    """docs/spikes.md ML0.2: (b) model missing -> RESOURCE_DOES_NOT_EXIST; (a) alias missing on an existing model
    -> INVALID_PARAMETER_VALUE, a generic code, so the message has to match as well."""
    msg = str(e)
    if e.error_code == "RESOURCE_DOES_NOT_EXIST":
        return f"Registered Model with name={NAME} not found" in msg
    if e.error_code == "INVALID_PARAMETER_VALUE":
        return f"Registered model alias {alias} not found" in msg
    return False


def _model(mv):
    tags = mv.tags or {}
    acc = tags.get("static_test_accuracy")
    return {"version": str(mv.version), "run_id": mv.run_id, "block": tags.get("block"),
            "uri": tags.get("storage_uri", mv.source), "artifact_root": tags.get("artifact_root"),
            "static_test_accuracy": float(acc) if acc not in (None, "", "None") else None}


def _read(alias):
    try:
        mv = client().get_model_version_by_alias(NAME, alias)
    except MlflowException as e:
        if _not_found(e, alias):
            return None
        raise
    return _model(mv)


def read_champion():
    return _read(CHAMPION)


def read_candidate():
    return _read(CANDIDATE)


def register(run, block, parent, **tags):
    """New version of NAME for a finished training run (artifacts serve/model.onnx + train/state_dict.pt logged).
    Creates the registered model on the first version of a lineage. No status tag yet: deploy sets it."""
    root = run.info.artifact_uri
    uri = f"{root}/serve"
    try:
        client().create_registered_model(NAME, description="EuroSAT ResNet-50, incremental fine-tuning chain")
    except MlflowException as e:
        if e.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    all_tags = {"block": block, "storage_uri": uri, "artifact_root": root,
                "parent_version": parent["version"] if parent else "", **tags}
    mv = client().create_model_version(NAME, source=uri, run_id=run.info.run_id, await_creation_for=0,
                                       tags={k: str(v) for k, v in all_tags.items() if v is not None})
    return _model(mv)


def set_champion(m, status):
    """status: "bootstrap" (first model of a lineage) or "promoted"."""
    client().set_registered_model_alias(NAME, CHAMPION, m["version"])
    client().set_model_version_tag(NAME, m["version"], "status", status)


def set_candidate(m):
    client().set_registered_model_alias(NAME, CANDIDATE, m["version"])
    client().set_model_version_tag(NAME, m["version"], "status", "canary")


def clear_candidate():
    """Deleting a missing alias does not raise (docs/spikes.md ML0.2): idempotent."""
    client().delete_registered_model_alias(NAME, CANDIDATE)


def tag_decision(m, status, **decision):
    client().set_model_version_tag(NAME, m["version"], "status", status)
    for k, v in decision.items():
        if v is not None:
            client().set_model_version_tag(NAME, m["version"], f"decision.{k}", str(v))


def log_decision(cand, champ, promoted, **details):
    """One run in DECISIONS_EXPERIMENT per promote / rollback. Best-effort: logs and returns on failure."""
    try:
        c = client()
        exp = c.get_experiment_by_name(DECISIONS_EXPERIMENT)
        exp_id = exp.experiment_id if exp else c.create_experiment(DECISIONS_EXPERIMENT)
        tags = {"registered_model": NAME, "promoted": str(bool(promoted)),
                "candidate_version": cand["version"], "candidate_run_id": cand["run_id"],
                "candidate_block": cand["block"], "champion_version": champ["version"] if champ else "",
                "champion_block": champ["block"] if champ else "", "evaluated_on": str(details.get("evaluated_on"))}
        run = c.create_run(exp_id, run_name=f"{cand['block']}@{details.get('evaluated_on')}", tags=tags)
        ts = int(time.time() * 1000)
        metrics = [Metric(k, float(v), ts, 0) for k, v in details.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)]
        c.log_batch(run.info.run_id, metrics=metrics + [Metric("promoted", float(bool(promoted)), ts, 0)],
                    tags=[RunTag("details", json.dumps(details))])
        c.set_terminated(run.info.run_id)
        return run.info.run_id
    except Exception as e:  # noqa: BLE001 - the version tags already hold the decision
        print(json.dumps({"event": "log_decision_failed", "t": round(time.time(), 3), "error": repr(e)}), flush=True)
        return None


def s3_parts(uri):
    """s3://bucket/a/b -> ("bucket", "a/b")."""
    if not uri.startswith("s3://"):
        raise ValueError(f"not an s3:// URI: {uri}")
    bucket, _, key = uri[len("s3://"):].partition("/")
    return bucket, key
