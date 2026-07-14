from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.recoverability import estimate_fast_recoverability_v2


def test_v2_returns_three_probabilities_and_default_config_is_legacy():
    config = FastTIEConfig()
    assert config.recoverability_mode == "legacy_v1"
    result = estimate_fast_recoverability_v2(
        {"raw_content": "65", "semantic_category": "age"},
        {"unit_id": "I1", "action": "obfuscate", "visible_to_cloud": True, "transformed_content": "older adult", "metadata": {"transform": {"strategy": "age_bucket"}}},
        cloud_request_text="Age: older adult", config=config,
    )
    assert result.prior_probability is None
    assert result.prior_proxy is None
    assert result.target_channel_probability is not None
    assert result.observation_probability is not None
    assert result.calibrated is False


def test_candidate_precompute_has_no_observation_probability():
    result = estimate_fast_recoverability_v2(
        {"raw_content": "65"},
        {"action": "obfuscate", "transformed_content": "older adult", "metadata": {"transform": {"strategy": "age_bucket"}}},
        mode="candidate_precompute",
    )
    assert result.observation_probability is None
    assert not result.actual_request_available
    assert not result.request_boundary_checked
