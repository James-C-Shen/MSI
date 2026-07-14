import pytest

from te_msi.audit.recovery_calibration import (
    BRIER_DEFINITION_VERSION,
    CALIBRATION_ARTIFACT_VERSION,
    apply_recovery_calibration,
    temperature_softmax,
)


def _artifact():
    return {
        "version": CALIBRATION_ARTIFACT_VERSION,
        "brier_definition_version": BRIER_DEFINITION_VERSION,
        "global_temperature": {"prior": 2.0},
        "per_category_temperatures": {"prior": {"medication": 0.5}},
        "support_counts": {"prior": 100},
        "per_category_support_counts": {"prior": {"medication": 25}},
    }


def test_calibration_preserves_raw_and_uses_category_then_global():
    logits = [0.0, 2.0]
    category = apply_recovery_calibration(logits, target_index=1, channel="prior", semantic_category="medication", artifact=_artifact())
    global_result = apply_recovery_calibration(logits, target_index=1, channel="prior", semantic_category="age", artifact=_artifact())
    assert category["raw_probability"] == pytest.approx(temperature_softmax(logits)[1])
    assert category["calibrated_probability"] == pytest.approx(temperature_softmax(logits, 0.5)[1])
    assert category["calibration_backoff"] == "category"
    assert global_result["calibration_backoff"] == "global"


def test_old_artifact_is_rejected_without_overwriting_raw():
    result = apply_recovery_calibration([0.0, 1.0], target_index=1, channel="prior", semantic_category="age", artifact={"version": "v2"})
    assert not result["calibrated"]
    assert result["calibration_backoff"] == "unsupported_artifact_version"
