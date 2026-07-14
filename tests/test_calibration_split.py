import pytest

from te_msi.parser.calibration import select_threshold, stable_calibration_split


def test_calibration_split_is_stable_disjoint_and_order_independent() -> None:
    ids = [f"medqa_{index}" for index in range(108)]
    first = stable_calibration_split(ids)
    second = stable_calibration_split(reversed(ids))
    assert first == second
    assert set(first["calibration"]).isdisjoint(first["heldout"])
    assert set(first["calibration"]) | set(first["heldout"]) == set(ids)
    assert 55 <= len(first["calibration"]) <= 75


def test_threshold_selection_respects_precision_floor_and_support_contract() -> None:
    rows = [
        {"threshold": 0.4, "precision": 0.5, "recall": 0.9, "f1": 0.64},
        {"threshold": 0.6, "precision": 0.8, "recall": 0.6, "f1": 0.68},
    ]
    assert select_threshold(rows)["threshold"] == 0.6
    assert select_threshold(rows, minimum_precision=0.9) is None
    with pytest.raises(ValueError):
        select_threshold(rows, minimum_precision=1.1)
