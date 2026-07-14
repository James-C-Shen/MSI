from scripts.build_fast_recoverability_calibration import build
from te_msi.exposure.fast_recoverability_calibration import validate_fast_recoverability_calibration


def test_fast_builder_requires_and_prefers_calibrated_closed_set_fields():
    row = {
        "semantic_category": "age", "strategy": "age_bucket", "action": "obfuscate", "emission_status": "emitted",
        "calibrated_prior_closed_set_probability": 0.1,
        "calibrated_target_closed_set_probability": 0.2,
        "calibrated_observation_closed_set_probability": 0.3,
        "observation_top1_success": True,
    }
    artifact = build([row], min_support=1)
    assert artifact["source_probabilities_calibrated"]
    assert artifact["source_probability_fields"][0] == "calibrated_prior_closed_set_probability"
    validate_fast_recoverability_calibration(artifact)
