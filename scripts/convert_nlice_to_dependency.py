#!/usr/bin/env python3
"""Convert Pri-Ddxplus_NLICE dataset to TE-MSI dependency training format.

NLICE logic:
  - question_init: full prompt with all symptoms
  - question_mask: prompt with some symptoms removed
  - symptoms_mask: symptoms REMOVED from question_mask (their impact is tested)
  - seed_evidence: the key evidence symptom selected as most important
  - restore_symptoms: symptoms to restore one-by-one (incremental restoration)

Dependency heuristic (no recall_value in streaming - uses NLICE metadata):
  - seed_evidence symptom        -> d = 0.90 (most impactful)
  - other symptoms in mask       -> d = 0.70 (removed to test impact)
  - symptoms in remain           -> d = 0.45 (kept, moderate importance)
  - age / sex                    -> d = 0.05 (demographic, low)
  - task_goal is excluded by default to avoid a fixed shortcut feature

If you have the non-streaming split with recall_value, set
--use-recall to compute delta_i = 1 - recall_value as the label instead.

Usage:
    python scripts/convert_nlice_to_dependency.py --output data/nlice_train.jsonl --max-samples 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.parser.rule_parser import RuleInformationParser  # noqa: E402
from te_msi.schemas import Task  # noqa: E402


ROLE_BY_CATEGORY = {
    "age": "reasoning_evidence",
    "gender": "reasoning_evidence",
    "symptom": "reasoning_evidence",
}


def build_prompt(row: dict) -> str:
    """Use full prompt with all symptoms."""
    return row["question_init"]


def assign_dependency(
    iu_text: str,
    iu_category: str,
    seed_evidence: str,
    symptoms_mask: list[str],
    symptoms_remain: list[str],
) -> float:
    """Assign NLICE-based dependency score.

    Args:
        iu_text: the text of the IU.
        iu_category: category from parser (e.g. 'symptom', 'age', 'task_goal').
        seed_evidence: the key symptom selected by NLICE.
        symptoms_mask: list of symptoms REMOVED from the masked prompt.
        symptoms_remain: list of symptoms KEPT in the masked prompt.
    """
    text_lower = iu_text.strip().lower()

    # Task goal is always essential
    if iu_category == "task_goal":
        return 0.95

    # Age / sex are low dependency (demographic context)
    if iu_category in ("age", "gender"):
        return 0.05

    # Symptoms: use NLICE metadata
    if iu_category == "symptom" or iu_category == "symptom":
        # Exact match or substring match
        def _matches(symptom_str: str) -> bool:
            s = symptom_str.strip().lower()
            return s == text_lower or s in text_lower or text_lower in s

        if any(_matches(s) for s in [seed_evidence]):
            return 0.90  # Key evidence - highest dependency
        if any(_matches(s) for s in symptoms_mask):
            return 0.70  # Removed in mask -> impactful
        if any(_matches(s) for s in symptoms_remain):
            return 0.45  # Kept -> moderate

    # Default for other categories (identifier, location, time, etc.)
    return 0.10


def convert_row(
    row: dict,
    parser: RuleInformationParser,
    include_task_goal: bool = False,
    use_recall: bool = False,
) -> dict | None:
    """Convert one NLICE row to a TE-MSI training record.

    Args:
        row: NLICE dataset row.
        parser: RuleInformationParser instance.
        include_task_goal: If True, keep the fixed diagnosis question as an IU.
        use_recall: If True, use recall_value from non-streaming split
            to compute delta-based dependency labels (Shapley-style).
    """
    prompt = build_prompt(row)
    task = Task(
        task_id=f"nlice-{row.get('csv_index', row.get('list_index', 0))}",
        task_type="medical_diagnosis",
        instruction="What is the likely diagnosis?",
        domain="medical",
    )

    units = parser.parse(prompt, task)
    if not include_task_goal:
        units = [unit for unit in units if unit.category != "task_goal"]
    units = [unit for unit in units if unit.category in {"age", "gender", "symptom"}]
    if not units or len(units) < 2:
        return None

    # If recall_value is available, use Shapley-style delta for the masked symptom
    recall = row.get("recall_value", None) if use_recall else None

    seed = row.get("seed_evidence", "")
    mask_symptoms = row.get("symptoms_mask", []) or []
    remain_symptoms = row.get("symptoms_remain", []) or []

    labels = []
    for unit in units:
        unit.role = ROLE_BY_CATEGORY.get(unit.category, "reasoning_evidence")
        unit.sensitivity = 0.0
        unit.task_dependency = 0.0
        if not unit.metadata.get("source"):
            unit.metadata["source"] = ["nlice_rule_parser"]
        if recall is not None:
            # Shapley-style: delta = 1 - recall (performance drop when IU removed)
            d = _compute_shapley_dependency(unit, seed, mask_symptoms, recall)
        else:
            d = assign_dependency(
                unit.text, unit.category,
                seed_evidence=seed,
                symptoms_mask=mask_symptoms,
                symptoms_remain=remain_symptoms,
            )
        labels.append(max(0.0, min(1.0, round(d, 4))))  # clip to [0,1], no sum-to-1

    return {
        "task": task.to_dict(),
        "prompt": prompt,
        "information_units": [u.to_dict() for u in units],
        "dependency_labels": labels,
        "metadata": {
            "dataset": "nlice",
            "supervision": "weak_shapley_style",
            "seed_evidence": seed,
            "symptoms_mask": mask_symptoms,
            "symptoms_remain": remain_symptoms,
            "include_task_goal": include_task_goal,
            "use_recall": use_recall,
        },
    }


def _compute_shapley_dependency(unit, seed_evidence: str,
                                 symptoms_mask: list[str],
                                 recall_value: float) -> float:
    """Compute Shapley-style dependency using NLICE recall_value.

    recall_value = LLM accuracy when the symptom is removed.
    delta = 1.0 - recall_value = performance drop.
    Higher delta -> higher dependency.
    """
    text_lower = unit.text.strip().lower()
    cat = unit.category

    if cat == "task_goal":
        return 1.0  # task is always essential
    if cat in ("age", "gender"):
        return 0.05

    # Symptoms: if in mask, dependency = delta (performance impact)
    def _matches(symptom_str: str) -> bool:
        s = symptom_str.strip().lower()
        return s == text_lower or s in text_lower or text_lower in s

    if any(_matches(s) for s in symptoms_mask):
        return 1.0 - recall_value  # Shapley delta
    return 0.5  # moderate for non-masked symptoms


def main():
    parser_args = argparse.ArgumentParser(
        description="Convert NLICE dataset to TE-MSI dependency format"
    )
    parser_args.add_argument("--output", default="data/nlice_train.jsonl")
    parser_args.add_argument("--max-samples", type=int, default=2000)
    parser_args.add_argument("--split", default="train")
    parser_args.add_argument(
        "--include-task-goal",
        action="store_true",
        help="Include the fixed diagnosis question as an IU. Default: exclude it.",
    )
    parser_args.add_argument("--use-recall", action="store_true",
                             help="Use recall_value for delta-based dependency (non-streaming only)")
    args = parser_args.parse_args()

    from datasets import load_dataset

    print(f"Loading NLICE {args.split} split (streaming)...")
    ds = load_dataset("wjwilliam/Pri-Ddxplus_NLICE", split=args.split, streaming=True)

    parser_obj = RuleInformationParser()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for row in ds:
            try:
                record = convert_row(
                    row,
                    parser_obj,
                    include_task_goal=args.include_task_goal,
                    use_recall=args.use_recall,
                )
            except Exception:
                continue
            if record is None:
                continue
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            if count % 200 == 0:
                print(f"  {count} records written...")
            if count >= args.max_samples:
                break

    print(f"Done: {count} records -> {output_path}")


if __name__ == "__main__":
    main()
