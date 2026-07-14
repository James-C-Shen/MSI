from __future__ import annotations

import pytest

from scripts.check_direct_visibility_acceptance import (
    CheckReport,
    _render,
    _single_action_change,
    check_search,
    classify_action_transition,
)


def _row(trace: list[dict[str, object]], *, utility_satisfied: bool = False) -> dict[str, object]:
    return {
        "sample_id": "medqa_176",
        "status": "ok",
        "fast_tie": {"total_exposure": trace[-1]["exposure"]},
        "search": {
            "search_trace": trace,
            "utility_constraint_satisfied": utility_satisfied,
        },
    }


def _item(action: str, exposure: float, **extra: object) -> dict[str, object]:
    return {"state": {"I1": action}, "exposure": exposure, **extra}


def _check(trace: list[dict[str, object]], *, strict: bool = False) -> CheckReport:
    report = CheckReport()
    check_search(
        [_row(trace)],
        report,
        tolerance=1e-8,
        strict_search_monotonicity=strict,
    )
    return report


def test_single_action_change_is_canonical_and_order_independent() -> None:
    assert _single_action_change(
        {"I2": "ABSTRACT", "I1": "local"},
        {"I1": "local", "I2": "InformationAction.OBFUSCATE"},
    ) == ("I2", "abstract", "obfuscate")
    assert _single_action_change(
        {"I1": "local", "I2": "abstract"},
        {"I1": "retain", "I2": "obfuscate"},
    ) is None
    assert _single_action_change({"I1": "local"}, {"I2": "local"}) is None


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("obfuscate", "abstract", "between_transforms"),
        ("abstract", "obfuscate", "between_transforms"),
        ("local", "abstract", "local_to_transformed"),
        ("obfuscate", "local", "transformed_to_local"),
        ("abstract", "retain", "to_retain"),
        ("retain", "local", "from_retain"),
        ("local", "local", "same"),
        ("mystery", "retain", "unknown"),
    ],
)
def test_transition_classification(old: str, new: str, expected: str) -> None:
    assert classify_action_transition(old, new) == expected


@pytest.mark.parametrize(
    "trace",
    [
        [_item("obfuscate", 0.50), _item("abstract", 0.25)],
        [_item("abstract", 0.50), _item("obfuscate", 0.25)],
    ],
)
def test_between_transform_decrease_is_warning_and_final_pass(trace) -> None:
    report = _check(trace)
    rendered = _render(report)

    assert report.ok
    assert not report.hard_invariant_failures
    assert len(report.allowed_non_monotonic_transitions) == 1
    assert "medqa_176/I1" in report.allowed_non_monotonic_transitions[0]
    assert "delta=-0.2500" in report.allowed_non_monotonic_transitions[0]
    assert "FINAL: PASS" in rendered
    assert "one-step information-release" not in rendered


def test_retain_increase_passes_and_checks_unit_direct_visibility() -> None:
    report = _check(
        [
            _item("obfuscate", 0.25),
            _item("retain", 0.75, direct_visibility_by_unit={"I1": 1.0}),
        ]
    )
    assert report.ok
    assert not report.hard_invariant_failures


def test_retain_exposure_decrease_is_hard_failure() -> None:
    report = _check(
        [
            _item("abstract", 0.50),
            _item("retain", 0.25, direct_visibility_by_unit={"I1": 1.0}),
        ]
    )
    assert not report.ok
    assert any(
        "retain transition reduced total exposure" in message
        for message in report.hard_invariant_failures
    )


def test_retain_direct_visibility_below_one_is_hard_failure() -> None:
    report = _check(
        [
            _item("obfuscate", 0.25),
            _item("retain", 0.75, direct_visibility_by_unit={"I1": 0.9}),
        ]
    )
    assert not report.ok
    assert any(
        "Retain transition direct_visibility=0.9000" in message
        for message in report.hard_invariant_failures
    )


def test_two_unit_change_is_counted_without_single_unit_attribution() -> None:
    report = _check(
        [
            {"state": {"I1": "local", "I2": "obfuscate"}, "exposure": 0.2},
            {"state": {"I1": "abstract", "I2": "retain"}, "exposure": 0.3},
        ]
    )
    assert report.ok
    assert report.transition_statistics["multi_action"] == 1


def test_unknown_action_transition_is_hard_failure() -> None:
    report = _check([_item("local", 0.0), _item("teleport", 0.1)])
    assert not report.ok
    assert any("Unknown action transition" in message for message in report.hard_invariant_failures)


def test_unsatisfied_utility_is_warning_not_acceptance_failure() -> None:
    report = _check([_item("obfuscate", 0.50), _item("abstract", 0.25)])
    assert report.ok
    assert any("Utility constraint satisfied for 0/1" in message for message in report.warnings)


def test_strict_mode_only_upgrades_suspicious_transition() -> None:
    normal = _check([_item("local", 0.50), _item("abstract", 0.25)])
    strict = _check([_item("local", 0.50), _item("abstract", 0.25)], strict=True)
    between_strict = _check([_item("obfuscate", 0.50), _item("abstract", 0.25)], strict=True)

    assert normal.ok
    assert not strict.ok
    assert between_strict.ok
