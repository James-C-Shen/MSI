from __future__ import annotations

import math

import pytest

from scripts.compare_search_neighbor_modes import compare_results, render_markdown


def _row(
    sample_id: str,
    *,
    exposure: float | None,
    utility: float | None = 1.0,
    passed: bool = True,
    action: str = "abstract",
    evaluations: int = 3,
    generated: int = 5,
    api_calls: int = 3,
    runtime: float = 1.0,
) -> dict:
    return {
        "sample_id": sample_id,
        "fast_tie": {"total_exposure": exposure},
        "utility": {"utility": utility, "passed": passed},
        "allocation_policy": {"allocated_units": [{"unit_id": "I1", "action": action}]},
        "search": {
            "utility_constraint_satisfied": passed,
            "evaluations": evaluations,
            "generated_states": generated,
            "runtime_seconds": runtime,
        },
        "diagnostics": {"utility": {"cloud_calls": api_calls}},
    }


def test_compare_pairs_samples_and_tracks_missing_rows() -> None:
    report = compare_results(
        [_row("both", exposure=0.4), _row("ordered_only", exposure=0.5)],
        [_row("both", exposure=0.3), _row("all_only", exposure=0.2)],
    )

    assert report["sample_count"] == 3
    assert report["paired_sample_count"] == 1
    assert report["missing_from_ordered_forward"] == ["all_only"]
    assert report["missing_from_all_actions"] == ["ordered_only"]
    assert report["all_actions_lower_exposure_count"] == 1


def test_infeasible_rows_are_excluded_only_from_feasible_exposure() -> None:
    report = compare_results(
        [_row("ok", exposure=0.2), _row("fail", exposure=0.8, utility=0.2, passed=False)],
        [_row("ok", exposure=0.3), _row("fail", exposure=0.7, utility=0.3, passed=False)],
    )

    assert report["ordered_forward_pass_rate"] == 0.5
    assert report["ordered_forward_mean_final_exposure"] == 0.5
    assert report["ordered_forward_mean_feasible_exposure"] == 0.2
    assert report["all_actions_mean_feasible_exposure"] == 0.3


def test_policy_differences_and_both_exposure_directions_are_counted() -> None:
    report = compare_results(
        [_row("a", exposure=0.4, action="abstract"), _row("b", exposure=0.2)],
        [_row("a", exposure=0.3, action="obfuscate"), _row("b", exposure=0.4)],
    )

    assert report["final_policy_difference_rate"] == 0.5
    assert report["all_actions_lower_exposure_count"] == 1
    assert report["ordered_forward_lower_exposure_count"] == 1


def test_missing_and_nan_metrics_are_ignored_by_means() -> None:
    report = compare_results(
        [_row("a", exposure=math.nan, utility=None, runtime=math.nan)],
        [_row("a", exposure=0.3, utility=0.9)],
    )

    assert report["ordered_forward_mean_final_exposure"] is None
    assert report["ordered_forward"]["mean_final_utility"] is None
    assert report["ordered_forward_mean_runtime"] is None
    assert report["samples"][0]["exposure_comparison"] == "missing"


def test_exposure_tolerance_controls_equal_classification() -> None:
    ordered = [_row("a", exposure=0.3)]
    all_actions = [_row("a", exposure=0.300001)]

    loose = compare_results(ordered, all_actions, exposure_tolerance=1e-4)
    strict = compare_results(ordered, all_actions, exposure_tolerance=1e-8)

    assert loose["equal_exposure_count"] == 1
    assert strict["ordered_forward_lower_exposure_count"] == 1
    with pytest.raises(ValueError, match="non-negative"):
        compare_results([], [], exposure_tolerance=-1)


def test_markdown_contains_required_metric_table() -> None:
    markdown = render_markdown(compare_results([_row("a", exposure=0.2)], [_row("a", exposure=0.2)]))
    assert "| Metric | ordered_forward | all_actions |" in markdown
    assert "Mean generated states" in markdown
    assert "Equal exposure within tolerance: 1" in markdown
