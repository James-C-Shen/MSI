import pytest

from te_msi.audit.recovery_calibration import BRIER_DEFINITION_VERSION, closed_set_metrics


def test_normalized_multiclass_brier_is_bounded():
    rows = [{"logits": [-100.0, 100.0], "target_index": 0}]
    result = closed_set_metrics(rows)
    assert result["brier_score"] == pytest.approx(1.0)
    assert 0.0 <= result["brier_score"] <= 1.0
    assert result["brier_definition_version"] == BRIER_DEFINITION_VERSION
