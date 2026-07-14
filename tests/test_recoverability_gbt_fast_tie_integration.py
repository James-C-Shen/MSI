from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from tests.recoverability_gbt_test_helpers import metadata, synthetic_rows


def _artifact(tmp_path):
    artifact_metadata = metadata()
    artifact_metadata.attacker_profile_id = "medqa_calibration_pool_white_box_v3"
    estimator = GBTRecoverabilityEstimator.fit(synthetic_rows(), metadata=artifact_metadata)
    path = tmp_path / "recoverability_gbt_smoke_v1.joblib"
    estimator.save(str(path))
    return path


def _estimate(estimator):
    units = [{
        "id": "I1", "raw_content": "Alice", "semantic_category": "person_name",
        "privacy_risk": 0.9, "task_dependency": 0.5,
    }]
    allocation = {"allocated_units": [{
        "unit_id": "I1", "raw_content": "Alice", "semantic_category": "person_name",
        "action": "obfuscate", "transformed_content": "A***", "visible_to_cloud": True,
        "metadata": {"transform": {"strategy": "mask_partial"}},
    }]}
    return estimator.estimate(
        {"domain": "medical", "task_type": "medical_recommendation", "dataset": "medqa"},
        units, allocation, {}, "Patient: A***",
        emission_manifest=[{"unit_id": "I1", "mention_id": "I1", "emission_status": "emitted"}],
    )


def test_fast_tie_learned_mode_uses_gbt_without_changing_default_total_formula(tmp_path):
    path = _artifact(tmp_path)
    estimator = FastTIEEstimator(FastTIEConfig(
        recoverability_mode="learned_gbt_v1",
        recoverability_gbt_artifact_path=str(path),
        recoverability_attacker_profile_id="medqa_calibration_pool_white_box_v3",
        recoverability_total_component="diagnostic_only",
        enable_semantic_embeddings=False,
    ))
    result = _estimate(estimator)
    unit = result.unit_exposures[0]
    assert unit.recoverability_metadata["source"] == "learned_gbt_v1"
    assert unit.observation_recoverability is not None
    counters = result.metadata["recoverability_runtime_counters"]
    assert counters["gbt_predict_calls"] > 0
    assert counters["attack_model_calls"] == 0
    assert counters["candidate_scorer_calls"] == 0
    assert counters["cloud_api_calls"] == 0
    assert counters["silent_fallback_count"] == 0
