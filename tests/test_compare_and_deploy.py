from pathlib import Path
from unittest.mock import MagicMock

import pytest
from kubernetes.client.exceptions import ApiException
from mlflow.exceptions import MlflowException

import compare_and_deploy as cd
import registry
from conftest import register

TAGS = ["serving.kserve.io/enable-tag-routing", "autoscaling.knative.dev/target-burst-capacity"]


@pytest.fixture
def api(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(cd, "_api", lambda: mock)
    return mock


@pytest.fixture
def champ(mlf):
    m = register("block_00")
    registry.set_champion(m, "bootstrap")
    return m


def body(api):
    return api.patch_namespaced_custom_object.call_args.kwargs["body"]


def status(mlf, m):
    return mlf.models[registry.NAME]["versions"][m["version"]].tags.get("status")


def test_bootstrap_patches_existing_isvc_to_full_traffic(mlf, api):
    cand = register("block_03")
    assert cd.deploy_canary(cand) == "bootstrap"
    assert body(api)["spec"]["predictor"] == {"canaryTrafficPercent": None, "model": {"storageUri": cand["uri"]}}
    assert registry.read_champion() == cand
    assert registry.read_candidate() is None
    assert status(mlf, cand) == "bootstrap"


def test_bootstrap_creates_missing_isvc(mlf, api):
    cand = register("block_03")
    api.patch_namespaced_custom_object.side_effect = ApiException(status=404)
    assert cd.deploy_canary(cand) == "bootstrap"
    manifest = api.create_namespaced_custom_object.call_args.kwargs["body"]
    assert manifest["spec"]["predictor"]["model"]["storageUri"] == cand["uri"]
    assert cand["uri"].startswith("s3://mlflow/")
    assert manifest["spec"]["predictor"]["minReplicas"] == 0
    assert "canaryTrafficPercent" not in manifest["spec"]["predictor"]
    assert all(tag in manifest["metadata"]["annotations"] for tag in TAGS)
    assert registry.read_champion() == cand


def test_canary_patch_body(mlf, api, champ):
    cand = register("block_03", parent=champ)
    assert cd.deploy_canary(cand) == "canary"
    assert body(api)["spec"]["predictor"] == {"canaryTrafficPercent": cd.CANARY_PERCENT,
                                              "model": {"storageUri": cand["uri"]}}
    assert all(tag in body(api)["metadata"]["annotations"] for tag in TAGS)
    assert registry.read_candidate() == cand
    assert registry.read_champion() == champ
    assert status(mlf, cand) == "canary"


def test_failed_patch_moves_no_alias(mlf, api, champ):
    cand = register("block_03", parent=champ)
    api.patch_namespaced_custom_object.side_effect = ApiException(status=500)
    with pytest.raises(ApiException):
        cd.deploy_canary(cand)
    assert registry.read_candidate() is None
    assert registry.read_champion() == champ
    assert status(mlf, cand) is None


def test_failed_bootstrap_patch_moves_no_alias(mlf, api):
    cand = register("block_00")
    api.patch_namespaced_custom_object.side_effect = ApiException(status=500)
    with pytest.raises(ApiException):
        cd.deploy_canary(cand)
    assert registry.read_champion() is None


def test_registry_outage_fails_before_patch(mlf, api, champ):
    cand = register("block_03", parent=champ)
    mlf.down = True
    with pytest.raises(MlflowException):
        cd.deploy_canary(cand)
    api.patch_namespaced_custom_object.assert_not_called()


def test_failed_promote_patch_moves_no_alias(mlf, api, champ):
    cand = register("block_03", parent=champ)
    registry.set_candidate(cand)
    api.patch_namespaced_custom_object.side_effect = ApiException(status=500)
    with pytest.raises(ApiException):
        cd.promote(cand, p=0.01)
    assert registry.read_champion() == champ and registry.read_candidate() == cand


def test_promote_removes_canary_and_swaps_champion(mlf, api, champ):
    cand = register("block_03", parent=champ)
    registry.set_candidate(cand)
    cd.promote(cand, p=0.01)
    assert body(api)["spec"]["predictor"] == {"canaryTrafficPercent": None}
    assert registry.read_champion() == cand
    assert registry.read_candidate() is None
    assert status(mlf, cand) == "promoted"
    assert mlf.models[registry.NAME]["versions"][cand["version"]].tags["decision.p"] == "0.01"


def test_rollback_pins_champion_with_zero_canary(mlf, api, champ):
    cand = register("block_03", parent=champ)
    registry.set_candidate(cand)
    cd.rollback(cand, p=0.4)
    assert body(api)["spec"]["predictor"] == {"canaryTrafficPercent": 0}
    assert registry.read_champion() == champ
    assert registry.read_candidate() is None
    assert status(mlf, cand) == "rejected"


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


def test_every_patch_carries_target_and_window(mlf, api, champ):
    cd.deploy_canary(register("block_03", parent=champ))
    ann = body(api)["metadata"]["annotations"]
    assert ann["autoscaling.knative.dev/target"] == "1"
    assert ann["autoscaling.knative.dev/window"] == "6s"


def test_created_isvc_uses_max_replicas(mlf, api):
    api.patch_namespaced_custom_object.side_effect = ApiException(status=404)
    cd.deploy_canary(register("block_00"))
    assert api.create_namespaced_custom_object.call_args.kwargs["body"]["spec"]["predictor"]["maxReplicas"] == 3
