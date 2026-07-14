#!/usr/bin/env python3
"""Compare existing ordered-forward and all-actions search JSONL results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} is not a JSON object")
        rows.append(value)
    return rows


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mean(values: Iterable[float | None]) -> float | None:
    finite = [value for value in values if value is not None and math.isfinite(value)]
    return fmean(finite) if finite else None


def _selected_actions(row: dict[str, Any]) -> dict[str, str]:
    search = row.get("search") if isinstance(row.get("search"), dict) else {}
    action_map = search.get("final_action_map")
    if isinstance(action_map, dict):
        return {str(key): str(value) for key, value in sorted(action_map.items())}
    allocation = row.get("allocation_policy") if isinstance(row.get("allocation_policy"), dict) else {}
    return {
        str(unit.get("unit_id", unit.get("id", ""))): str(unit.get("action", "unknown"))
        for unit in allocation.get("allocated_units", [])
        if isinstance(unit, dict)
    }


def _extract(row: dict[str, Any], fallback_mode: str) -> dict[str, Any]:
    search = row.get("search") if isinstance(row.get("search"), dict) else {}
    utility = row.get("utility") if isinstance(row.get("utility"), dict) else {}
    diagnostics = row.get("diagnostics") if isinstance(row.get("diagnostics"), dict) else {}
    utility_diagnostics = diagnostics.get("utility") if isinstance(diagnostics.get("utility"), dict) else {}
    fast_tie = row.get("fast_tie") if isinstance(row.get("fast_tie"), dict) else {}
    passed = bool(search.get("utility_constraint_satisfied", utility.get("passed", False)))
    final_utility = _finite_float(utility.get("utility", utility.get("score")))
    if final_utility is None:
        trace = search.get("search_trace", [])
        if isinstance(trace, list) and trace and isinstance(trace[-1], dict):
            final_utility = _finite_float(trace[-1].get("utility"))
    return {
        "sample_id": str(row.get("sample_id", "")),
        "utility_constraint_satisfied": passed,
        "final_exposure": _finite_float(fast_tie.get("total_exposure")),
        "final_utility": final_utility,
        "evaluations": _finite_float(search.get("evaluations")),
        "generated_states": _finite_float(search.get("generated_states", search.get("exposure_evaluations"))),
        "api_calls": _finite_float(
            search.get("total_api_calls", utility_diagnostics.get("cloud_calls", diagnostics.get("api_calls")))
        ),
        "runtime_seconds": _finite_float(
            search.get("runtime_seconds", diagnostics.get("runtime_seconds", row.get("runtime_seconds")))
        ),
        "selected_actions": _selected_actions(row),
        "neighbor_mode": str(search.get("neighbor_mode", fallback_mode)),
        "optimality_guarantee": search.get("optimality_guarantee"),
    }


def compare_results(
    ordered_rows: list[dict[str, Any]],
    all_action_rows: list[dict[str, Any]],
    *,
    exposure_tolerance: float = 1e-8,
) -> dict[str, Any]:
    if exposure_tolerance < 0:
        raise ValueError("exposure_tolerance must be non-negative")
    ordered = {
        str(row.get("sample_id")): _extract(row, "ordered_forward")
        for row in ordered_rows
        if row.get("sample_id") is not None
    }
    all_actions = {
        str(row.get("sample_id")): _extract(row, "all_actions")
        for row in all_action_rows
        if row.get("sample_id") is not None
    }
    paired_ids = sorted(set(ordered) & set(all_actions))
    details: list[dict[str, Any]] = []
    policy_differences = 0
    all_lower = 0
    ordered_lower = 0
    equal = 0
    for sample_id in paired_ids:
        left = ordered[sample_id]
        right = all_actions[sample_id]
        policy_differs = left["selected_actions"] != right["selected_actions"]
        policy_differences += int(policy_differs)
        left_exposure = left["final_exposure"]
        right_exposure = right["final_exposure"]
        exposure_comparison = "missing"
        if left_exposure is not None and right_exposure is not None:
            delta = right_exposure - left_exposure
            if abs(delta) <= exposure_tolerance:
                equal += 1
                exposure_comparison = "equal"
            elif delta < 0:
                all_lower += 1
                exposure_comparison = "all_actions_lower"
            else:
                ordered_lower += 1
                exposure_comparison = "ordered_forward_lower"
        details.append(
            {
                "sample_id": sample_id,
                "ordered_forward": left,
                "all_actions": right,
                "policy_differs": policy_differs,
                "exposure_comparison": exposure_comparison,
            }
        )

    def summary(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
        values = list(rows.values())
        return {
            "sample_count": len(values),
            "utility_pass_rate": _mean([float(row["utility_constraint_satisfied"]) for row in values]),
            "mean_final_exposure": _mean(row["final_exposure"] for row in values),
            "mean_feasible_exposure": _mean(
                row["final_exposure"] if row["utility_constraint_satisfied"] else None
                for row in values
            ),
            "mean_final_utility": _mean(row["final_utility"] for row in values),
            "mean_evaluations": _mean(row["evaluations"] for row in values),
            "mean_generated_states": _mean(row["generated_states"] for row in values),
            "mean_api_calls": _mean(row["api_calls"] for row in values),
            "mean_runtime": _mean(row["runtime_seconds"] for row in values),
        }

    ordered_summary = summary(ordered)
    all_summary = summary(all_actions)
    paired_count = len(paired_ids)
    return {
        "sample_count": len(set(ordered) | set(all_actions)),
        "paired_sample_count": paired_count,
        "missing_from_ordered_forward": sorted(set(all_actions) - set(ordered)),
        "missing_from_all_actions": sorted(set(ordered) - set(all_actions)),
        "ordered_forward": ordered_summary,
        "all_actions": all_summary,
        "ordered_forward_pass_rate": ordered_summary["utility_pass_rate"],
        "all_actions_pass_rate": all_summary["utility_pass_rate"],
        "ordered_forward_mean_final_exposure": ordered_summary["mean_final_exposure"],
        "all_actions_mean_final_exposure": all_summary["mean_final_exposure"],
        "ordered_forward_mean_feasible_exposure": ordered_summary["mean_feasible_exposure"],
        "all_actions_mean_feasible_exposure": all_summary["mean_feasible_exposure"],
        "ordered_forward_mean_evaluations": ordered_summary["mean_evaluations"],
        "all_actions_mean_evaluations": all_summary["mean_evaluations"],
        "ordered_forward_mean_generated_states": ordered_summary["mean_generated_states"],
        "all_actions_mean_generated_states": all_summary["mean_generated_states"],
        "ordered_forward_mean_api_calls": ordered_summary["mean_api_calls"],
        "all_actions_mean_api_calls": all_summary["mean_api_calls"],
        "ordered_forward_mean_runtime": ordered_summary["mean_runtime"],
        "all_actions_mean_runtime": all_summary["mean_runtime"],
        "final_policy_difference_rate": policy_differences / paired_count if paired_count else 0.0,
        "all_actions_lower_exposure_count": all_lower,
        "ordered_forward_lower_exposure_count": ordered_lower,
        "equal_exposure_count": equal,
        "exposure_tolerance": exposure_tolerance,
        "samples": details,
    }


def _format(value: Any, *, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    return f"{number:.2%}" if percent else f"{number:.4f}"


def render_markdown(report: dict[str, Any]) -> str:
    ordered = report["ordered_forward"]
    all_actions = report["all_actions"]
    rows = [
        ("Utility pass rate", "utility_pass_rate", True),
        ("Mean final exposure", "mean_final_exposure", False),
        ("Mean feasible exposure", "mean_feasible_exposure", False),
        ("Mean final utility", "mean_final_utility", False),
        ("Mean evaluations", "mean_evaluations", False),
        ("Mean generated states", "mean_generated_states", False),
        ("Mean API calls", "mean_api_calls", False),
        ("Mean runtime", "mean_runtime", False),
    ]
    lines = [
        "# Search neighbor-mode comparison",
        "",
        f"Paired samples: {report['paired_sample_count']} / {report['sample_count']}",
        "",
        "| Metric | ordered_forward | all_actions |",
        "|---|---:|---:|",
    ]
    for label, key, percent in rows:
        lines.append(f"| {label} | {_format(ordered[key], percent=percent)} | {_format(all_actions[key], percent=percent)} |")
    lines.extend(
        [
            "",
            f"- Final policy difference rate: {report['final_policy_difference_rate']:.2%}",
            f"- all_actions lower exposure: {report['all_actions_lower_exposure_count']}",
            f"- ordered_forward lower exposure: {report['ordered_forward_lower_exposure_count']}",
            f"- Equal exposure within tolerance: {report['equal_exposure_count']}",
            f"- Missing from ordered_forward: {report['missing_from_ordered_forward']}",
            f"- Missing from all_actions: {report['missing_from_all_actions']}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordered-forward", required=True, type=Path)
    parser.add_argument("--all-actions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--exposure-tolerance", type=float, default=1e-8)
    args = parser.parse_args()
    report = compare_results(
        _load_jsonl(args.ordered_forward),
        _load_jsonl(args.all_actions),
        exposure_tolerance=args.exposure_tolerance,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_markdown(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
