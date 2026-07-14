from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from tests.recoverability_gbt_test_helpers import metadata, synthetic_rows


def test_candidate_precompute_predicts_prior_and_target_but_not_observation(tmp_path):
    artifact_metadata = metadata()
    artifact_metadata.attacker_profile_id = "medqa_calibration_pool_white_box_v3"
    model = GBTRecoverabilityEstimator.fit(synthetic_rows(), metadata=artifact_metadata)
    path = tmp_path / "model.joblib"
    model.save(str(path))
    estimator = FastTIEEstimator(FastTIEConfig(
        recoverability_mode="learned_gbt_v1", recoverability_gbt_artifact_path=str(path),
        recoverability_attacker_profile_id="medqa_calibration_pool_white_box_v3",
        enable_semantic_embeddings=False,
    ))
    output = estimator.precompute_candidate_features(
        [{"id": "I1", "raw_content": "42", "semantic_category": "age"}],
        {"I1": [{
            "action": "obfuscate", "transformed_content": "adult", "visible_to_cloud": True,
            "metadata": {"transform": {"strategy": "age_bucket"}},
        }]},
    )["I1"]["obfuscate"]
    assert output["prior_recoverability"] is not None
    assert output["target_channel_recoverability"] is not None
    assert output["observation_recoverability"] is None
    assert output["metadata"]["recoverability"]["actual_request_available"] is False
