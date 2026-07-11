#!/usr/bin/env python
"""Audit the deterministic IU parser on the four Operationalize datasets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.parser.ner_llm_parser import NERLLMInformationParser
from te_msi.parser.task_parser import RuleBasedTaskParser
from te_msi.schemas import Task


REQUIRED_IU_FIELDS = {
    "id",
    "raw_content",
    "span",
    "semantic_category",
    "role",
    "privacy_risk",
    "task_dependency",
    "source",
}
OPEN_TASK_TYPES = {"general_qa", "open_ended_chat", "document_polishing"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _task_family(task_type: str, domain: str | None) -> str:
    normalized = str(task_type or "").lower()
    domain = str(domain or "").lower()
    if domain == "medical" or normalized.startswith("medical"):
        return "medical"
    if domain == "legal" or normalized.startswith("legal"):
        return "legal"
    if normalized in OPEN_TASK_TYPES or domain in {"general", "document"}:
        return "open"
    return domain or normalized or "unknown"


def _valid_span(prompt: str, unit: dict[str, Any]) -> bool:
    span = unit.get("span")
    if span is None:
        return True
    if not isinstance(span, list) or len(span) != 2:
        return False
    start, end = span
    if not isinstance(start, int) or not isinstance(end, int) or not (0 <= start < end <= len(prompt)):
        return False
    return prompt[start:end] == str(unit.get("raw_content", ""))


def _overlap(left: list[int] | None, right: list[int] | None) -> bool:
    if not left or not right or len(left) != 2 or len(right) != 2:
        return False
    return not (left[1] <= right[0] or left[0] >= right[1])


def _entity_metrics(expected_units: list[dict[str, Any]], parsed_units: list[dict[str, Any]]) -> dict[str, int]:
    targets = [
        unit for unit in expected_units
        if isinstance(unit.get("metadata"), dict) and unit["metadata"].get("baseline_entity")
    ]
    covered = 0
    exact = 0
    category = 0
    for target in targets:
        overlaps = [unit for unit in parsed_units if _overlap(target.get("span"), unit.get("span"))]
        if overlaps:
            covered += 1
        if any(unit.get("span") == target.get("span") for unit in overlaps):
            exact += 1
        if any(
            str(unit.get("semantic_category", "")).lower()
            == str(target.get("semantic_category", "")).lower()
            for unit in overlaps
        ):
            category += 1
    return {"targets": len(targets), "covered": covered, "exact": exact, "category": category}


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Normalized Operationalize benchmark JSONL")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--task-source",
        choices=["auto", "dataset"],
        default="auto",
        help="Infer task from prompt or use the benchmark task/domain as an oracle hint",
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    rows = _read_jsonl(Path(args.input))
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No audit rows found")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    details_path = output_dir / "parser_audit_details.jsonl"
    iu_parser = NERLLMInformationParser(use_llm=False, enable_gliner=False)
    task_parser = RuleBasedTaskParser()
    details: list[dict[str, Any]] = []
    failures = 0

    with details_path.open("w", encoding="utf-8") as handle:
        with tqdm(
            rows,
            total=len(rows),
            desc="IU parser audit",
            unit="sample",
            dynamic_ncols=True,
            disable=args.no_progress,
        ) as progress:
            for row in progress:
                dataset = str(row.get("dataset", "unknown"))
                progress.set_postfix(dataset=dataset, ok=len(details), fail=failures, refresh=False)
                try:
                    prompt = str(row["prompt"])
                    started = time.perf_counter()
                    expected_task = row.get("task") or {}
                    if args.task_source == "dataset":
                        seed_task = Task(
                            task_id=str(row.get("sample_id", "audit")),
                            task_type=str(expected_task.get("task_type", "general_qa")),
                            instruction=str(expected_task.get("instruction", row.get("instruction", "answer the user request"))),
                            domain=expected_task.get("domain"),
                            utility_threshold=float(expected_task.get("utility_threshold", 0.8)),
                            metadata={"audit_task_source": "dataset"},
                        )
                    else:
                        seed_task = task_parser.parse(prompt, task_id=str(row.get("sample_id", "audit")))
                    parsed_task, parsed = iu_parser.parse_with_task(prompt, seed_task)
                    elapsed = time.perf_counter() - started
                    units = [unit.to_dict() for unit in parsed]
                    expected_type = str(expected_task.get("task_type", ""))
                    expected_domain = expected_task.get("domain")
                    entity = _entity_metrics(row.get("information_units") or [], units)
                    whole_prompt_unit = any(
                        str(unit.get("raw_content", "")).strip() == prompt.strip()
                        for unit in units
                    )
                    fallback_categories = {"prompt_content", "content", "background"}
                    detail = {
                        "status": "ok",
                        "sample_id": row.get("sample_id"),
                        "dataset": dataset,
                        "expected_task_type": expected_type,
                        "parsed_task": parsed_task.to_dict(),
                        "task_type_exact": parsed_task.task_type == expected_type,
                        "task_family_match": _task_family(parsed_task.task_type, parsed_task.domain)
                        == _task_family(expected_type, expected_domain),
                        "unit_count": len(units),
                        "task_goal_present": any(unit.get("semantic_category") == "task_goal" for unit in units),
                        "whole_prompt_unit": whole_prompt_unit,
                        "fallback_only": bool(units) and all(
                            str(unit.get("semantic_category", "")).lower() in fallback_categories for unit in units
                        ),
                        "all_roles_present": all(bool(unit.get("role")) for unit in units),
                        "schema_valid": all(REQUIRED_IU_FIELDS <= set(unit) for unit in units),
                        "spans_attached": sum(unit.get("span") is not None for unit in units),
                        "spans_valid": all(_valid_span(prompt, unit) for unit in units),
                        "categories": [str(unit.get("semantic_category", "")) for unit in units],
                        "entity_metrics": entity,
                        "parse_seconds": round(elapsed, 6),
                        "information_units": units,
                    }
                    handle.write(json.dumps(detail, ensure_ascii=False) + "\n")
                    handle.flush()
                    details.append(detail)
                except Exception as exc:
                    failures += 1
                    if args.strict:
                        raise
                    tqdm.write(f"[WARN] {row.get('sample_id')}: {exc}", file=sys.stderr)

    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for detail in details:
        by_dataset[detail["dataset"]].append(detail)

    summaries: dict[str, Any] = {}
    for dataset, records in sorted(by_dataset.items()):
        entity_totals = Counter()
        categories = Counter()
        for record in records:
            entity_totals.update(record["entity_metrics"])
            categories.update(record["categories"])
        unit_total = sum(record["unit_count"] for record in records)
        attached_total = sum(record["spans_attached"] for record in records)
        summaries[dataset] = {
            "samples": len(records),
            "task_type_exact_rate": _ratio(sum(record["task_type_exact"] for record in records), len(records)),
            "task_family_match_rate": _ratio(sum(record["task_family_match"] for record in records), len(records)),
            "mean_units": round(unit_total / len(records), 4),
            "empty_rate": _ratio(sum(record["unit_count"] == 0 for record in records), len(records)),
            "task_goal_rate": _ratio(sum(record["task_goal_present"] for record in records), len(records)),
            "whole_prompt_unit_rate": _ratio(sum(record["whole_prompt_unit"] for record in records), len(records)),
            "fallback_only_rate": _ratio(sum(record["fallback_only"] for record in records), len(records)),
            "schema_valid_rate": _ratio(sum(record["schema_valid"] for record in records), len(records)),
            "roles_present_rate": _ratio(sum(record["all_roles_present"] for record in records), len(records)),
            "span_valid_rate": _ratio(sum(record["spans_valid"] for record in records), len(records)),
            "span_attachment_rate": _ratio(attached_total, unit_total),
            "baseline_entity_span_coverage": _ratio(entity_totals["covered"], entity_totals["targets"]),
            "baseline_entity_exact_boundary_recall": _ratio(entity_totals["exact"], entity_totals["targets"]),
            "baseline_entity_category_recall": _ratio(entity_totals["category"], entity_totals["targets"]),
            "baseline_entity_targets": entity_totals["targets"],
            "mean_parse_seconds": round(sum(record["parse_seconds"] for record in records) / len(records), 6),
            "category_counts": dict(categories.most_common()),
        }

    summary = {
        "input": args.input,
        "parser_mode": "fast_deterministic_no_gliner_no_llm",
        "task_source": args.task_source,
        "rows_requested": len(rows),
        "successful_samples": len(details),
        "failed_samples": failures,
        "datasets": summaries,
        "notes": [
            "The benchmark adapter's pii_dict is used only as audit ground truth, not parser input.",
            "Entity span coverage can be high when a parser emits a larger sentence-level IU; exact-boundary and category recall are stricter.",
        ],
    }
    (output_dir / "parser_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
