import pytest
from mlflow.exceptions import MlflowException

import registry
from conftest import make_run, register


def test_empty_registry_has_no_champion(mlf):
    assert registry.read_champion() is None  # registered model missing (RESOURCE_DOES_NOT_EXIST)
    assert registry.read_candidate() is None


def test_alias_missing_on_existing_model_is_none(mlf):
    register("block_00")
    assert registry.read_champion() is None  # INVALID_PARAMETER_VALUE + "alias ... not found"


def test_outage_raises_instead_of_no_champion(mlf):
    mlf.down = True
    with pytest.raises(MlflowException):
        registry.read_champion()


def test_other_invalid_parameter_error_raises(mlf, monkeypatch):
    def boom(name, alias):
        raise mlf._err("Invalid model name", "INVALID_PARAMETER_VALUE")
    monkeypatch.setattr(mlf, "get_model_version_by_alias", boom)
    with pytest.raises(MlflowException):
        registry.read_champion()


def test_register_bootstrap_version(mlf):
    m = register("block_00", acc=0.81)
    assert m == {"version": "1", "run_id": "run-block_00", "block": "block_00",
                 "uri": "s3://mlflow/1/run-block_00/artifacts/serve", "artifact_root": "s3://mlflow/1/run-block_00/artifacts",
                 "static_test_accuracy": 0.81}
    mv = mlf.models[registry.NAME]["versions"]["1"]
    assert mv.source == m["uri"]
    assert mv.tags["parent_version"] == "" and mv.tags["seed"] == "0" and "status" not in mv.tags
    registry.set_champion(m, "bootstrap")
    assert registry.read_champion() == m
    assert mlf.alias("champion").tags["status"] == "bootstrap"


def test_second_version_records_parent(mlf):
    champ = register("block_00")
    cand = register("block_03", parent=champ)
    assert cand["version"] == "2"
    assert mlf.models[registry.NAME]["versions"]["2"].tags["parent_version"] == "1"


def test_canary_promote_and_rollback_tags(mlf):
    champ = register("block_00")
    registry.set_champion(champ, "bootstrap")
    cand = register("block_03", parent=champ)
    registry.set_candidate(cand)
    assert registry.read_candidate() == cand
    assert mlf.alias("candidate").tags["status"] == "canary"

    registry.set_champion(cand, "promoted")
    registry.clear_candidate()
    registry.tag_decision(cand, "promoted", b=40, c=3, p=1e-9, candidate_p95_ms=None)
    assert registry.read_champion()["version"] == "2" and registry.read_candidate() is None
    tags = mlf.models[registry.NAME]["versions"]["2"].tags
    assert tags["status"] == "promoted" and tags["decision.b"] == "40" and "decision.candidate_p95_ms" not in tags

    rejected = register("block_07", parent=cand)
    registry.set_candidate(rejected)
    registry.clear_candidate()
    registry.tag_decision(rejected, "rejected", p=0.4)
    assert mlf.models[registry.NAME]["versions"]["3"].tags["status"] == "rejected"
    assert registry.read_champion()["version"] == "2"


def test_clear_candidate_is_idempotent(mlf):
    register("block_00")
    registry.clear_candidate()
    registry.clear_candidate()


def test_log_decision_writes_one_run(mlf):
    champ, cand = register("block_00"), register("block_03")
    run_id = registry.log_decision(cand, champ, True, evaluated_on="block_04", b=40, c=3, p=1e-9, pairs=500,
                                   candidate_acc=0.9, champion_acc=0.8, candidate_p95_ms=None)
    run = mlf.runs[run_id]
    assert run["status"] == "FINISHED" and run["name"] == "block_03@block_04"
    assert run["tags"]["candidate_version"] == "2" and run["tags"]["champion_version"] == "1"
    assert run["tags"]["candidate_run_id"] == "run-block_03" and run["tags"]["promoted"] == "True"
    assert run["metrics"]["b"] == 40 and run["metrics"]["promoted"] == 1.0 and "candidate_p95_ms" not in run["metrics"]
    assert mlf.experiments == {registry.DECISIONS_EXPERIMENT: "1"}


def test_log_decision_is_best_effort(mlf):
    champ, cand = register("block_00"), register("block_03")
    mlf.down = True
    assert registry.log_decision(cand, champ, False, evaluated_on="block_04") is None


def test_register_reuses_existing_model(mlf):
    registry.register(make_run("a"), "block_00", None)
    registry.register(make_run("b"), "block_01", None)
    assert len(mlf.models[registry.NAME]["versions"]) == 2


def test_s3_parts():
    assert registry.s3_parts("s3://mlflow/7/abc/artifacts/train/state_dict.pt") == ("mlflow", "7/abc/artifacts/train/state_dict.pt")
    with pytest.raises(ValueError):
        registry.s3_parts("mlflow-artifacts:/7/abc")


def test_missing_tracking_uri_raises(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(registry, "_client", None)
    with pytest.raises(RuntimeError):
        registry.read_champion()
