from te_msi.audit.recovery_calibration import temperature_softmax


def test_candidate_softmax_is_normalized_and_temperature_positive():
    values = temperature_softmax([-1.0, 0.0, 2.0], temperature=2.0)
    assert abs(sum(values) - 1.0) < 1e-12
    assert all(0.0 <= value <= 1.0 for value in values)
