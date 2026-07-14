import numpy as np

from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from tests.recoverability_gbt_test_helpers import metadata, prediction_row, synthetic_rows


def test_gbt_learns_nonlinear_teacher_signal_better_than_global_mean():
    rows = synthetic_rows()
    estimator = GBTRecoverabilityEstimator.fit(rows[:90], metadata=metadata())
    predictions = np.asarray([estimator.predict(**prediction_row(row)).p_obs_hat for row in rows[90:]])
    labels = np.asarray([row["label_p_obs"] for row in rows[90:]])
    model_mae = np.mean(np.abs(predictions - labels))
    baseline_mae = np.mean(np.abs(np.mean([row["label_p_obs"] for row in rows[:90]]) - labels))
    assert model_mae < baseline_mae
