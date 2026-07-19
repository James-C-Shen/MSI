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



def test_gbt_fits_validation_only_probability_calibrators():
    rows = synthetic_rows(180)
    estimator = GBTRecoverabilityEstimator.fit(rows[:120], metadata=metadata())
    estimator.fit_calibrators(rows[120:], min_samples=50)
    assert all(estimator.calibrators[channel] is not None for channel in ("prior", "target", "observation"))
    assert estimator.metadata.student_calibration_counts == {
        "prior": 60,
        "target": 60,
        "observation": 60,
    }
    prediction = estimator.predict(**prediction_row(rows[-1]))
    assert 0.0 <= prediction.p_obs_hat <= 1.0
