from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from tests.recoverability_gbt_test_helpers import metadata, prediction_row, synthetic_rows


def test_request_boundary_hard_rules_override_gbt_and_precompute_is_unavailable():
    rows = synthetic_rows()
    estimator = GBTRecoverabilityEstimator.fit(rows, metadata=metadata())
    kwargs = prediction_row(rows[0])
    kwargs["deterministic_evidence"] = {
        "target_exact_emitted": True,
        "raw_in_actual_request": True,
        "final_observation_available": True,
    }
    exact = estimator.predict(**kwargs)
    assert exact.p_target_hat == 1
    assert exact.p_obs_hat == 1
    assert exact.target_source == "deterministic_exact_target"
    assert exact.observation_source == "deterministic_actual_request"

    kwargs["observation_features"] = None
    kwargs["deterministic_evidence"] = {"final_observation_available": False}
    precompute = estimator.predict(**kwargs)
    assert precompute.p_obs_hat is None
    assert precompute.observation_source == "unavailable"

    kwargs["observation_features"] = rows[0]["observation_features"]
    kwargs["deterministic_evidence"] = {
        "same_entity_visible_elsewhere": True, "final_observation_available": True,
    }
    same_entity = estimator.predict(**kwargs)
    assert same_entity.p_obs_hat == 1
    assert same_entity.observation_source == "deterministic_same_entity"
