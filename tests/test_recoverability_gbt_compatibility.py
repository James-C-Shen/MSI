import pytest

from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from tests.recoverability_gbt_test_helpers import metadata, synthetic_rows


def test_artifact_compatibility_mismatch_is_a_clear_error(tmp_path):
    estimator = GBTRecoverabilityEstimator.fit(synthetic_rows(), metadata=metadata())
    path = tmp_path / "model.joblib"
    estimator.save(str(path))
    with pytest.raises(ValueError, match="attacker_profile_id"):
        GBTRecoverabilityEstimator.load(str(path), attacker_profile_id="wrong_profile")
    with pytest.raises(ValueError, match="candidate_count_policy"):
        GBTRecoverabilityEstimator.load(str(path), candidate_count_policy=4)
