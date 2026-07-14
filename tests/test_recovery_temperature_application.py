from te_msi.audit.recovery_calibration import BRIER_DEFINITION_VERSION, CALIBRATION_ARTIFACT_VERSION, apply_recovery_calibration


def test_temperature_application_keeps_uncalibrated_field_null():
    result = apply_recovery_calibration([0.0, 1.0], target_index=1, channel="prior", semantic_category="age", artifact=None)
    assert result["raw_probability"] is not None
    assert result["calibrated_probability"] is None
    artifact = {"version": CALIBRATION_ARTIFACT_VERSION, "brier_definition_version": BRIER_DEFINITION_VERSION, "global_temperature": {"prior": 2.0}, "per_category_temperatures": {}, "support_counts": {"prior": 3}, "per_category_support_counts": {}}
    calibrated = apply_recovery_calibration([0.0, 1.0], target_index=1, channel="prior", semantic_category="age", artifact=artifact)
    assert calibrated["calibrated"]
    assert calibrated["calibrated_probability"] is not None
