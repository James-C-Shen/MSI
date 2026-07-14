from te_msi.audit.recovery_calibration import closed_set_metrics, fit_temperature, temperature_softmax

def test_temperature_and_metrics_are_reproducible():
    rows=[{"logits":[2.0,1.0],"target_index":0},{"logits":[0.2,1.2],"target_index":1}]
    assert fit_temperature(rows)==fit_temperature(rows)
    assert abs(sum(temperature_softmax([1,2],.7))-1)<1e-9
    metrics=closed_set_metrics(rows,1.0)
    for key in ("top1_accuracy","top5_accuracy","brier_score","ece"):
        assert 0<=metrics[key]<=1
    assert metrics["nll"]>=0
