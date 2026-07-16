#!/usr/bin/env python3
"""Generate deterministic category/search acceptance artifacts without cloud APIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_category_action_comparison import analyze_action_comparison, render_report as render_action_report
from scripts.check_category_normalization import audit_payloads, render_report as render_category_report
from scripts.compare_search_neighbor_modes import compare_results, render_markdown
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.schemas import ExposureEstimate, UtilityEstimate
from te_msi.allocation.searcher import OperationalizePriorityQueueSearcher
from te_msi.pipeline.action_comparison import ActionComparisonRunner


def _alias_units() -> list[dict[str, Any]]:
    return [
        {"id": "I1", "raw_content": "John Smith", "semantic_category": "Name", "privacy_risk": 0.95, "task_dependency": 0.05, "metadata": {"baseline_entity": True}},
        {"id": "I2", "raw_content": "Massachusetts General Hospital", "semantic_category": "Medical Institution", "privacy_risk": 0.70, "task_dependency": 0.40, "metadata": {"baseline_entity": True}},
        {"id": "I3", "raw_content": "HIV", "semantic_category": "Disease", "privacy_risk": 0.95, "task_dependency": 0.80, "metadata": {"baseline_entity": True}},
        {"id": "I4", "raw_content": "CD4=123", "semantic_category": "Lab Result", "privacy_risk": 0.90, "task_dependency": 0.80, "metadata": {"baseline_entity": True}},
        {"id": "I5", "raw_content": "Generate treatment advice", "semantic_category": "Task", "privacy_risk": 0.10, "task_dependency": 1.00},
    ]


class _OfflineExposure:
    def estimate(self, cloud_observation, policy) -> ExposureEstimate:
        del cloud_observation
        state = tuple(unit.action.value for unit in policy.allocated_units)
        if state == ("local", "abstract"):
            score = 0.20
        elif "retain" in state:
            score = 0.90
        elif state == ("local", "obfuscate"):
            score = 0.30
        elif state == ("obfuscate", "local"):
            score = 0.35
        elif state == ("obfuscate", "abstract"):
            score = 0.40
        elif state == ("abstract", "obfuscate"):
            score = 0.50
        else:
            score = 0.60
        return ExposureEstimate(total_exposure=score, details={"state": state})


class _OfflineUtility:
    def __init__(self) -> None:
        self.calls = 0

    def estimate(self, cloud_observation, policy) -> UtilityEstimate:
        del cloud_observation
        self.calls += 1
        state = tuple(unit.action.value for unit in policy.allocated_units)
        feasible = state == ("local", "abstract") or "retain" in state
        return UtilityEstimate(utility=1.0 if feasible else 0.0, details={
            "estimator": "offline_acceptance_fixture",
            "is_end_task_utility": False,
            "utility_evidence_type": "dry_run",
        })


def _search_row(mode: str) -> dict[str, Any]:
    task = {"task_type": "medical_advice", "domain": "medical", "instruction": "answer"}
    units = _alias_units()[:2]
    candidates = ActionCandidateGenerator().generate(units, task)
    utility = _OfflineUtility()
    policy = OperationalizePriorityQueueSearcher(
        max_evaluations=None,
        neighbor_mode=mode,
    ).search(
        task=task,
        units=units,
        candidates=candidates,
        exposure_estimator=_OfflineExposure(),
        utility_estimator=utility,
        utility_threshold=0.8,
    )
    return {
        "status": "ok",
        "sample_id": "offline_alias_search",
        "fast_tie": {"total_exposure": policy.exposure.total_exposure},
        "utility": {"utility": policy.utility.utility, "passed": policy.utility.utility >= 0.8},
        "allocation_policy": policy.to_dict(),
        "search": {**policy.metadata, "runtime_seconds": 0.0},
        "diagnostics": {"utility": {"cloud_calls": 0, "offline_utility_calls": utility.calls}},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/category_normalization_v1"))
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    task = {
        "task_id": "category-v1-offline",
        "task_type": "medical_advice",
        "instruction": "Generate treatment advice",
        "domain": "medical",
    }
    roots = [{"task": task, "information_units": _alias_units()}]
    category_report, normalized_roots = audit_payloads(roots)
    category_report["status"] = "pass" if category_report["unknown_count"] == 0 else "warn"
    category_report["canonical_coverage"] = category_report["canonical_count"] / category_report["total_units"]
    category_report["alias_applied_rate"] = category_report["alias_applied_count"] / category_report["total_units"]
    (output / "category_normalization_report.json").write_text(
        json.dumps(category_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "category_normalization_report.txt").write_text(
        render_category_report(category_report), encoding="utf-8"
    )

    action_result = ActionComparisonRunner(
        checkpoint_dir="unused",
        backbone_path="unused",
        cloud_model_path="unused",
        local_model_path="unused",
        device="cpu",
        dry_run=True,
        run_cloud=False,
        exposure_estimator="fast_tie_v1",
        enable_exposure_embeddings=False,
    ).run(
        prompt="John Smith at Massachusetts General Hospital has HIV and CD4=123.",
        task_type="medical_advice",
        instruction="Generate treatment advice",
        domain="medical",
        policy_names=["bootstrap", "all_retain", "privacy_first", "utility_first", "abstract_clinical"],
        parsed_input={"task": task, "information_units": _alias_units()},
    )
    action_report = analyze_action_comparison(action_result)
    (output / "action_comparison_result.json").write_text(
        json.dumps(action_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "action_comparison_report.json").write_text(
        json.dumps(action_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "action_comparison_report.txt").write_text(
        render_action_report(action_report), encoding="utf-8"
    )

    ordered_row = _search_row("ordered_forward")
    all_actions_row = _search_row("all_actions")
    comparison = compare_results([ordered_row], [all_actions_row])
    (output / "neighbor_mode_comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "neighbor_mode_comparison.md").write_text(
        render_markdown(comparison), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
