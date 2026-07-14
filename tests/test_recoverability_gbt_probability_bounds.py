import math

from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from tests.recoverability_gbt_test_helpers import metadata, prediction_row, synthetic_rows


def test_all_three_channel_predictions_are_finite_probabilities():
    rows = synthetic_rows()
    estimator = GBTRecoverabilityEstimator.fit(rows, metadata=metadata())
    result = estimator.predict(**prediction_row(rows[0]))
    for value in (result.p_prior_hat, result.p_target_hat, result.p_obs_hat):
        assert math.isfinite(value)
        assert 0 <= value <= 1
