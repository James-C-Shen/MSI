#!/usr/bin/env python3
"""Analyze category-normalization behavior in an offline ActionComparison result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from te_msi.categories import CANONICAL_CATEGORIES, summarize_category_normalization
from te_msi.allocation.transforms import summarize_transform_results


def analyze_action_comparison(data: dict[str, Any]) -> dict[str, Any]:
    units = [unit for unit in data.get("information_units", []) if isinstance(unit, dict)]
    category_summary = summarize_category_normalization(units)
    category_summary["canonical_coverage"] = (
        category_summary["canonical_count"] / category_summary["total_units"]
        if category_summary["total_units"]
        else 0.0
    )
    category_summary["alias_applied_rate"] = (
        category_summary["alias_applied_count"] / category_summary["total_units"]
        if category_summary["total_units"]
        else 0.0
    )

    transform_rows: list[dict[str, Any]] = []
    action_distributions: dict[str, dict[str, int]] = {}
    indirect_total = 0
    indirect_nonzero = 0
    joint_activations = 0
    all_retain_joint_exposure: float | None = None
    for policy in data.get("policy_results", []):
        if not isinstance(policy, dict):
            continue
        policy_name = str(policy.get("policy_name", "unknown"))
        allocated = (policy.get("allocation_policy") or {}).get("allocated_units", [])
        distribution: dict[str, int] = {}
        for unit in allocated:
            if not isinstance(unit, dict):
                continue
            action = str(unit.get("action", "unknown"))
            distribution[action] = distribution.get(action, 0) + 1
            transform_rows.append(unit)
        action_distributions[policy_name] = dict(sorted(distribution.items()))

        fast_tie = policy.get("fast_tie") or {}
        for unit in fast_tie.get("unit_exposures", []):
            if not isinstance(unit, dict):
                continue
            indirect_total += 1
            indirect_nonzero += int(float(unit.get("indirect_inference", 0.0) or 0.0) > 0.0)
        joint_activations += sum(
            bool(record.get("activated"))
            for record in fast_tie.get("joint_exposures", [])
            if isinstance(record, dict)
        )
        if policy_name == "all_retain" and fast_tie.get("joint_exposure") is not None:
            all_retain_joint_exposure = float(fast_tie["joint_exposure"])

    transform_summary = summarize_transform_results(transform_rows)
    return {
        "category_normalization": category_summary,
        "all_categories_canonical": all(
            unit.get("semantic_category") in CANONICAL_CATEGORIES for unit in units
        ),
        "transforms": transform_summary,
        "indirect_nonzero_unit_count": indirect_nonzero,
        "indirect_unit_count": indirect_total,
        "indirect_nonzero_unit_rate": indirect_nonzero / indirect_total if indirect_total else 0.0,
        "joint_template_activation_count": joint_activations,
        "all_retain_joint_exposure": all_retain_joint_exposure,
        "per_policy_action_distribution": action_distributions,
    }


def render_report(report: dict[str, Any]) -> str:
    categories = report["category_normalization"]
    transforms = report["transforms"]
    lines = [
        "Category normalization ActionComparison report",
        "",
        f"- Canonical coverage: {categories['canonical_coverage']:.2%}",
        f"- Alias applied: {categories['alias_applied_count']}/{categories['total_units']} ({categories['alias_applied_rate']:.2%})",
        f"- Unknown: {categories['unknown_count']}/{categories['total_units']} ({categories['unknown_rate']:.2%})",
        f"- Generic transform fallback rate: {transforms['generic_fallback_rate']:.2%}",
        f"- Indirect nonzero unit rate: {report['indirect_nonzero_unit_rate']:.2%}",
        f"- Joint template activations: {report['joint_template_activation_count']}",
        f"- All-retain joint exposure: {report['all_retain_joint_exposure']}",
        "",
        "Per-policy action distribution:",
    ]
    for policy, distribution in report["per_policy_action_distribution"].items():
        lines.append(f"- {policy}: {json.dumps(distribution, sort_keys=True)}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = analyze_action_comparison(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
