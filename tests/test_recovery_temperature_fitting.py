from te_msi.audit.recovery_calibration import fit_temperature


def test_temperature_grid_fit_is_positive_and_deterministic():
    rows = [{"logits": [0.0, 2.0], "target_index": 1}, {"logits": [2.0, 0.0], "target_index": 0}]
    assert fit_temperature(rows) == fit_temperature(rows)
    assert fit_temperature(rows) > 0
