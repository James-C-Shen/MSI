import pytest

from te_msi.exposure.recoverability_gbt_metrics import global_mean_baseline, regression_metrics


def test_metrics_and_global_mean_are_finite_and_correct():
    metrics = regression_metrics([0.1, 0.5, 0.9], [0.2, 0.5, 0.8])
    assert metrics["mae"] > 0
    assert metrics["rmse"] >= metrics["mae"]
    means = global_mean_baseline([{
        "label_p_prior": 0.2, "label_p_target": 0.4, "label_p_obs": 0.6, "sample_weight": 1,
    }, {
        "label_p_prior": 0.4, "label_p_target": 0.6, "label_p_obs": 0.8, "sample_weight": 1,
    }])
    assert means == pytest.approx({"prior": 0.3, "target": 0.5, "observation": 0.7})
