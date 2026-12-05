from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException

import app as monitor
import compare_and_deploy as cd
import registry
from conftest import register

KEY = "eurosat/blocks/{}.npz"
SPLIT = {"url": "http://plain", "latestCreatedRevision": "r2", "latestReadyRevision": "r2",
         "traffic": [{"tag": "latest", "revisionName": "r2", "url": "http://latest", "percent": 10},
                     {"tag": "prev", "revisionName": "r1", "url": "http://prev", "percent": 90}]}
PLAIN = {"url": "http://plain", "traffic": [{"tag": "latest", "revisionName": "r1", "url": "http://latest"}]}


@pytest.fixture
def env(s3, mlf, monkeypatch):
    published = []
    api = MagicMock()
    monkeypatch.setattr(monitor, "s3", s3)
    monkeypatch.setattr(cd, "_api", lambda: api)
    monkeypatch.setattr(monitor, "publish_retrain", lambda key, reason, acc: published.append((key, reason, acc)))
    monkeypatch.setattr(cd, "predictor_status", lambda: PLAIN)
    return TestClient(monitor.app), s3, published


def post_block(client, block, champ_acc, cand_acc=None, n=1000, latency=100.0, seq=0):
    """Champion and candidate are right on their first accuracy*n images: the candidate's extra hits
    are discordant in its favour, none are discordant against it."""
    def rows(role, acc):
        return [{"block": block, "idx": i, "role": role, "pred": 1 if i < acc * n else 0, "label": 1,
                 "latency_ms": latency, "cold_flag": 0, "confidence": 0.75} for i in range(n)]
    client.post("/records", json={"block": block, "seq": seq, "records": rows("champion", champ_acc)})
    if cand_acc is not None:
        client.post("/records", json={"block": block, "seq": seq + 1, "records": rows("candidate", cand_acc)})
    return client.post("/block_done", json={"block": block, "block_key": KEY.format(block)}).json()


def seed(s3, champion="block_00", candidate=None, baseline=None):
    champ = register(champion)
    registry.set_champion(champ, "bootstrap")
    if candidate:
        registry.set_candidate(register(candidate, parent=champ))
    monitor.save_state({"baseline": baseline, "retrain_pending": None, "blocks": {}})


def test_mcnemar_exact_values():
    assert monitor.mcnemar_exact(0, 0) == 1.0
    assert monitor.mcnemar_exact(6, 0) == pytest.approx(0.03125)
    assert monitor.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert monitor.mcnemar_exact(0, 6) == monitor.mcnemar_exact(6, 0)
    assert monitor.mcnemar_exact(5, 5) == 1.0


def test_bootstrap_publishes_once(env):
    client, s3, published = env
    assert client.get("/targets").json()["phase"] == "no_champion"
    client.post("/block_done", json={"block": "block_00", "block_key": KEY.format("block_00")})
    assert [p[1] for p in published] == ["bootstrap"]
    assert client.get("/targets").json()["phase"] == "training"
    client.post("/block_done", json={"block": "block_01", "block_key": KEY.format("block_01")})
    assert len(published) == 1


def test_healthy_block_sets_baseline_and_does_not_retrain(env):
    client, s3, published = env
    seed(s3)
    post_block(client, "block_01", 0.95)
    assert published == []
    assert monitor.load_state()["baseline"] == 0.95


def test_accuracy_below_tau_publishes_exactly_one(env):
    client, s3, published = env
    seed(s3, baseline=0.95)
    post_block(client, "block_07", 0.80)
    post_block(client, "block_08", 0.78)  # pending: first message still in flight
    assert [p[0] for p in published] == [KEY.format("block_07")]


def test_drop_from_baseline_triggers_even_above_tau(env):
    client, s3, published = env
    seed(s3, baseline=0.95)
    post_block(client, "block_07", 0.88)
    assert len(published) == 1 and "baseline" in published[0][1]


def test_pending_clears_when_candidate_appears(env):
    client, s3, published = env
    seed(s3, baseline=0.95)
    post_block(client, "block_07", 0.80)
    registry.set_candidate(register("block_07"))
    assert monitor.load_state()["retrain_pending"] == "block_07"
    client.get("/targets")
    assert monitor.load_state()["retrain_pending"] is None


def test_no_decision_on_the_block_the_candidate_trained_on(env):
    client, s3, published = env
    seed(s3, candidate="block_07", baseline=0.95)
    result = post_block(client, "block_07", 0.80, 0.90)
    assert result["decision"] is None
    assert registry.read_candidate() is not None


def test_no_retrain_while_candidate_is_under_evaluation(env):
    client, s3, published = env
    seed(s3, candidate="block_07", baseline=0.95)
    post_block(client, "block_08", 0.70)  # no candidate records: nothing decided, nothing published
    assert published == []


def test_better_candidate_is_promoted_and_stale_score_does_not_retrain(env):
    client, s3, published = env
    seed(s3, candidate="block_07", baseline=0.95)
    result = post_block(client, "block_08", 0.80, 0.90)
    assert result["decision"]["promoted"] is True
    assert (result["decision"]["b"], result["decision"]["c"]) == (100, 0)
    assert registry.read_champion()["block"] == "block_07"
    assert published == []
    assert monitor.load_state()["baseline"] is None
    post_block(client, "block_09", 0.91)
    assert monitor.load_state()["baseline"] == 0.91


def test_not_significant_is_rolled_back(env):
    client, s3, published = env
    seed(s3, candidate="block_07", baseline=0.90)
    result = post_block(client, "block_08", 0.900, 0.902)
    assert result["decision"]["promoted"] is False
    assert registry.read_champion()["block"] == "block_00"
    assert registry.read_candidate() is None


def test_slo_breach_vetoes_a_better_candidate(env, monkeypatch):
    client, s3, published = env
    seed(s3, candidate="block_07", baseline=0.95)
    monkeypatch.setattr(monitor, "SLO_P95_MS", 50.0)
    result = post_block(client, "block_08", 0.80, 0.90)
    assert result["decision"]["promoted"] is False


def test_rollback_can_retrain_on_the_same_block(env):
    client, s3, published = env
    seed(s3, candidate="block_07", baseline=0.95)
    result = post_block(client, "block_08", 0.80, 0.80)
    assert result["decision"]["promoted"] is False
    assert [p[0] for p in published] == [KEY.format("block_08")]


def test_cold_requests_do_not_count_towards_the_slo():
    rows = {i: {"pred": 1, "label": 1, "latency_ms": 100.0, "cold_flag": 0} for i in range(99)}
    rows[99] = {"pred": 1, "label": 1, "latency_ms": 90000.0, "cold_flag": 1}
    assert monitor.summarize(rows)["p95_ms"] == 100.0


def test_block_done_retry_is_idempotent(env):
    client, s3, published = env
    seed(s3, baseline=0.95)
    first = post_block(client, "block_07", 0.80)
    second = client.post("/block_done", json={"block": "block_07", "block_key": KEY.format("block_07")}).json()
    assert first == second and len(published) == 1


def test_retried_batch_does_not_double_count(env):
    client, s3, published = env
    seed(s3, baseline=0.95)
    rows = [{"block": "b", "idx": 0, "role": "champion", "pred": 1, "label": 1, "latency_ms": 1, "cold_flag": 0}]
    client.post("/records", json={"block": "b", "seq": 0, "records": rows})
    client.post("/records", json={"block": "b", "seq": 1, "records": rows})
    assert len(monitor.load_records("b")["champion"]) == 1


def test_targets_shadow_only_when_candidate_is_ready(env, monkeypatch):
    client, s3, published = env
    seed(s3, candidate="block_07")
    monkeypatch.setattr(cd, "predictor_status", lambda: {**SPLIT, "latestReadyRevision": "r1"})
    assert client.get("/targets").json()["phase"] == "candidate_starting"
    monkeypatch.setattr(cd, "predictor_status", lambda: SPLIT)
    got = client.get("/targets").json()
    assert got["phase"] == "ready" and got["eval_role"] == "shadow"
    assert got["candidate_pending"] is True and got["candidate_revision"] == "r2"
    assert got["targets"] == [{"role": "champion", "url": "http://prev"}, {"role": "candidate", "url": "http://latest"}]


def test_rejected_tag_left_over_is_not_a_target(env, monkeypatch):
    client, s3, published = env
    seed(s3)
    monkeypatch.setattr(cd, "predictor_status", lambda: SPLIT)
    got = client.get("/targets").json()
    assert got["eval_role"] == "champion"
    assert got["candidate_pending"] is False and got["candidate_revision"] is None
    assert got["targets"] == [{"role": "champion", "url": "http://prev"}]


def test_confidence_is_reported_but_never_decides(env):
    client, s3, published = env
    seed(s3, baseline=0.95)
    result = post_block(client, "block_07", 0.95)
    assert result["champion"]["mean_confidence"] == 0.75
    assert monitor.load_state()["blocks"]["block_07"]["champion"]["mean_confidence"] == 0.75
    assert published == []


def test_records_without_confidence_still_score():
    rows = {0: {"pred": 1, "label": 1, "latency_ms": 1.0, "cold_flag": 0}}
    assert monitor.summarize(rows)["mean_confidence"] is None


def test_decision_exports_mcnemar_gauges(env):
    client, s3, _ = env
    seed(s3, candidate="block_07", baseline=0.95)
    post_block(client, "block_08", 0.80, 0.90)
    assert monitor.mcnemar_b.labels("block_08")._value.get() == 100
    assert monitor.mcnemar_c.labels("block_08")._value.get() == 0
    assert monitor.mcnemar_p.labels("block_08")._value.get() < 0.05


def test_drift_from_driver_is_stored_and_exported(env):
    client, s3, _ = env
    seed(s3, baseline=0.95)
    drift = {"kind": "season", "t": 0.75, "base": {"kind": "haze", "t": 0.8}}
    client.post("/records", json={"block": "block_14", "seq": 0, "records": [
        {"idx": 0, "role": "champion", "pred": 1, "label": 1, "latency_ms": 1.0, "cold_flag": 0, "confidence": 0.9}]})
    client.post("/block_done", json={"block": "block_14", "block_key": KEY.format("block_14"), "drift": drift})
    assert monitor.load_state()["blocks"]["block_14"]["drift"] == drift
    assert monitor.drift_t.labels("block_14", "season")._value.get() == 0.75
    assert monitor.drift_t.labels("block_14", "haze")._value.get() == 0.8


def test_drift_series_handles_clean_and_missing():
    assert monitor.drift_series({"kind": "clean", "t": 0.0}) == [("clean", 0.0)]
    assert monitor.drift_series(None) == []


def test_state_lives_in_the_monitor_bucket(env):
    client, s3, _ = env
    seed(s3, baseline=0.95)
    post_block(client, "block_07", 0.95)
    keys = {k for _, k in s3.objects}
    assert {b for b, _ in s3.objects} == {monitor.STATE_BUCKET}
    assert f"{registry.NAME}/monitor_state.json" in keys
    assert f"{registry.NAME}/records/block_07/0.json" in keys


def test_decision_is_tagged_on_the_version_and_logged_as_a_run(env, mlf):
    client, s3, _ = env
    seed(s3, candidate="block_07", baseline=0.95)
    result = post_block(client, "block_08", 0.80, 0.90)
    assert (result["decision"]["candidate_version"], result["decision"]["champion_version"]) == ("2", "1")
    tags = mlf.models[registry.NAME]["versions"]["2"].tags
    assert tags["status"] == "promoted" and tags["decision.evaluated_on"] == "block_08" and tags["decision.b"] == "100"
    (run,) = mlf.runs.values()
    assert run["tags"]["candidate_version"] == "2" and run["tags"]["champion_version"] == "1"
    assert run["tags"]["evaluated_on"] == "block_08" and run["metrics"]["b"] == 100


def test_rollback_tags_the_version_rejected(env, mlf):
    client, s3, _ = env
    seed(s3, candidate="block_07", baseline=0.90)
    post_block(client, "block_08", 0.900, 0.902)
    assert mlf.models[registry.NAME]["versions"]["2"].tags["status"] == "rejected"


def test_registry_outage_is_an_error_not_no_champion(env, mlf):
    client, s3, published = env
    seed(s3, baseline=0.95)
    mlf.down = True
    with pytest.raises(MlflowException):
        client.get("/targets")
    with pytest.raises(MlflowException):
        client.post("/block_done", json={"block": "block_07", "block_key": KEY.format("block_07")})
    assert published == []
