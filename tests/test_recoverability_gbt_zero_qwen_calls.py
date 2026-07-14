import pytest

from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from tests.recoverability_gbt_test_helpers import metadata, synthetic_rows
from tests.test_recoverability_gbt_fast_tie_integration import _estimate


def test_learned_mode_never_calls_legacy_or_attack_path(monkeypatch, tmp_path):
    artifact_metadata = metadata()
    artifact_metadata.attacker_profile_id = "medqa_calibration_pool_white_box_v3"
    model = GBTRecoverabilityEstimator.fit(synthetic_rows(), metadata=artifact_metadata)
    path = tmp_path / "model.joblib"
    model.save(str(path))

    def forbidden(*args, **kwargs):
        raise AssertionError("Qwen/legacy attack path must not run in learned_gbt_v1")

    monkeypatch.setattr("te_msi.exposure.fast_tie.estimate_fast_recoverability_v2", forbidden)
    estimator = FastTIEEstimator(FastTIEConfig(
        recoverability_mode="learned_gbt_v1",
        recoverability_gbt_artifact_path=str(path),
        recoverability_attacker_profile_id="medqa_calibration_pool_white_box_v3",
        enable_semantic_embeddings=False,
    ))
    result = _estimate(estimator)
    assert result.metadata["recoverability_runtime_counters"] == {
        "attack_model_calls": 0,
        "candidate_scorer_calls": 0,
        "cloud_api_calls": 0,
        "gbt_predict_calls": 3,
        "silent_fallback_count": 0,
    }


def test_learned_mode_has_no_silent_missing_artifact_fallback():
    with pytest.raises(FileNotFoundError):
        FastTIEEstimator(FastTIEConfig(
            recoverability_mode="learned_gbt_v1",
            recoverability_gbt_artifact_path="/definitely/missing/model.joblib",
            recoverability_attacker_profile_id="medqa_calibration_pool_white_box_v3",
        ))
