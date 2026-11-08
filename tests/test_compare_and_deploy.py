import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from kubernetes.client.exceptions import ApiException

import compare_and_deploy as cd

CAND = {"block": "block_03", "uri": "s3://models/p/candidates/block_03-1/serve"}
CHAMP = {"block": "block_00", "uri": "s3://models/p/candidates/block_00-1/serve"}
TAGS = ["serving.kserve.io/enable-tag-routing", "autoscaling.knative.dev/target-burst-capacity"]


@pytest.fixture
def api(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(cd, "_api", lambda: mock)
    return mock


def body(api):
    return api.patch_namespaced_custom_object.call_args.kwargs["body"]


def stored(s3, name):
    raw = s3.objects.get(("models", f"p/{name}"))
    return json.loads(raw) if raw else None


def events(s3):
    return [json.loads(line)["event"] for line in s3.objects["models", "p/history.jsonl"].splitlines()]


def test_bootstrap_patches_existing_isvc_to_full_traffic(s3, api):
    assert cd.deploy_canary(s3, "models", "p", CAND) == "bootstrap"
    assert body(api)["spec"]["predictor"] == {"canaryTrafficPercent": None, "model": {"storageUri": CAND["uri"]}}
    assert stored(s3, "champion.json") == CAND
    assert stored(s3, "candidate.json") is None
    assert events(s3) == ["bootstrap"]


def test_bootstrap_creates_missing_isvc(s3, api):
    api.patch_namespaced_custom_object.side_effect = ApiException(status=404)
    assert cd.deploy_canary(s3, "models", "p", CAND) == "bootstrap"
    manifest = api.create_namespaced_custom_object.call_args.kwargs["body"]
    assert manifest["spec"]["predictor"]["model"]["storageUri"] == CAND["uri"]
    assert manifest["spec"]["predictor"]["minReplicas"] == 0
    assert "canaryTrafficPercent" not in manifest["spec"]["predictor"]
    assert all(tag in manifest["metadata"]["annotations"] for tag in TAGS)


def test_canary_patch_body(s3, api):
    cd.write_champion(s3, "models", "p", CHAMP)
    assert cd.deploy_canary(s3, "models", "p", CAND) == "canary"
    assert body(api)["spec"]["predictor"] == {"canaryTrafficPercent": cd.CANARY_PERCENT,
                                              "model": {"storageUri": CAND["uri"]}}
    assert all(tag in body(api)["metadata"]["annotations"] for tag in TAGS)
    assert stored(s3, "candidate.json") == CAND
    assert stored(s3, "champion.json") == CHAMP


def test_failed_patch_leaves_state_alone(s3, api):
    cd.write_champion(s3, "models", "p", CHAMP)
    api.patch_namespaced_custom_object.side_effect = ApiException(status=500)
    with pytest.raises(ApiException):
        cd.deploy_canary(s3, "models", "p", CAND)
    assert stored(s3, "candidate.json") is None


def test_promote_removes_canary_and_swaps_champion(s3, api):
    cd.write_champion(s3, "models", "p", CHAMP)
    cd.write_candidate(s3, "models", "p", CAND)
    cd.promote(s3, "models", "p", CAND, p=0.01)
    assert body(api)["spec"]["predictor"] == {"canaryTrafficPercent": None}
    assert stored(s3, "champion.json") == CAND
    assert stored(s3, "candidate.json") is None
    assert events(s3) == ["promote"]


def test_rollback_pins_champion_with_zero_canary(s3, api):
    cd.write_champion(s3, "models", "p", CHAMP)
    cd.write_candidate(s3, "models", "p", CAND)
    cd.rollback(s3, "models", "p", CAND, p=0.4)
    assert body(api)["spec"]["predictor"] == {"canaryTrafficPercent": 0}
    assert stored(s3, "champion.json") == CHAMP
    assert stored(s3, "candidate.json") is None
    assert events(s3) == ["rollback"]


SPLIT = {"url": "http://plain", "latestCreatedRevision": "r2", "latestReadyRevision": "r2",
         "traffic": [{"tag": "latest", "revisionName": "r2", "url": "http://latest", "percent": 10},
                     {"tag": "prev", "revisionName": "r1", "url": "http://prev", "percent": 90}]}


def test_tag_urls_during_split():
    assert cd.tag_urls(SPLIT) == {"champion": "http://prev", "candidate": "http://latest"}


def test_tag_urls_after_promotion_falls_back_to_plain_url():
    status = {"url": "http://plain", "traffic": [{"tag": "latest", "revisionName": "r2", "url": "http://latest"}]}
    assert cd.tag_urls(status) == {"champion": "http://plain"}


def test_candidate_ready_needs_routed_ready_revision():
    assert cd.candidate_ready(SPLIT)
    assert not cd.candidate_ready({**SPLIT, "latestCreatedRevision": "r3"})
    assert not cd.candidate_ready({**SPLIT, "traffic": []})


def test_candidate_not_ready_until_prev_tag_is_published():
    assert not cd.candidate_ready({**SPLIT, "traffic": SPLIT["traffic"][:1]})


def versions_env():
    path = Path(__file__).resolve().parent.parent / "versions.env"
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line and not line.startswith("#"))


def test_campaign_serving_settings_match_versions_env():
    env = versions_env()
    assert cd.ANNOTATIONS["autoscaling.knative.dev/target"] == env["KNATIVE_TARGET"]
    assert cd.ANNOTATIONS["autoscaling.knative.dev/window"] == env["KNATIVE_WINDOW"]
    assert cd.MAX_REPLICAS == int(env["PREDICTOR_MAX_REPLICAS"])


def test_every_patch_carries_target_and_window(s3, api):
    cd.write_champion(s3, "models", "p", CHAMP)
    cd.deploy_canary(s3, "models", "p", CAND)
    ann = body(api)["metadata"]["annotations"]
    assert ann["autoscaling.knative.dev/target"] == "1"
    assert ann["autoscaling.knative.dev/window"] == "6s"


def test_created_isvc_uses_max_replicas(s3, api):
    api.patch_namespaced_custom_object.side_effect = ApiException(status=404)
    cd.deploy_canary(s3, "models", "p", CAND)
    assert api.create_namespaced_custom_object.call_args.kwargs["body"]["spec"]["predictor"]["maxReplicas"] == 3
