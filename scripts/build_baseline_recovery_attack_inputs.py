#!/usr/bin/env python
"""Adapt Operationalize-DM baseline final traces to the recovery-audit schema.

The baseline project stores its selected action map and final sanitized prompt
in ``stage=final`` search-trace records, while the MSI audit builder expects
allocation/emission fields.  This adapter joins the final trace back to the
same normalized 50x4 input rows and writes the usual attack/gold split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.io_utils import build_recovery_dataset, read_records, write_jsonl


ACTION_MAP = {
    "redact": "obfuscate",
    "abstract": "abstract",
    "retain": "retain",
}


def _stable_unit_id(sample_id: str, raw: str, index: int) -> str:
    digest = hashlib.sha1(f"{sample_id}\0{raw}\0{index}".encode("utf-8")).hexdigest()[:12]
    return f"baseline_{digest}"


def _load_input_rows(source: str | Path) -> dict[str, dict[str, Any]]:
    rows, _ = read_records(source, strict=True)
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or row.get("task", {}).get("task_id") or "")
        if sample_id:
            result[sample_id] = row
    return result


def _unit_candidates(row: dict[str, Any], raw: str) -> list[dict[str, Any]]:
    return [
        unit
        for unit in row.get("information_units", [])
        if str(unit.get("raw_content", "")) == raw
        and bool((unit.get("metadata") or {}).get("baseline_entity", True))
    ]


def _replacement(unit: dict[str, Any], action: str) -> str:
    metadata = unit.get("metadata") or {}
    if action == "abstract":
        return str(metadata.get("baseline_abstract") or metadata.get("abstract") or unit.get("raw_content", ""))
    if action == "obfuscate":
        return str(metadata.get("baseline_redact") or metadata.get("redact") or "[REDACTED]")
    return str(unit.get("raw_content", ""))


def _adapt_row(source: dict[str, Any], final: dict[str, Any], target_model: str) -> tuple[dict[str, Any] | None, str | None]:
    sample_id = str(final.get("item_id") or source.get("sample_id") or "")
    minimal = str(final.get("final_sanitized_prompt") or "")
    if not sample_id or not minimal:
        return None, "missing_item_id_or_final_sanitized_prompt"

    actions: dict[str, str] = {}
    for raw, action in (final.get("selected_action_map") or {}).items():
        actions[str(raw)] = ACTION_MAP.get(str(action).lower(), str(action).lower())
    for raw in final.get("frozen_entities") or []:
        actions.setdefault(str(raw), "retain")
    if not actions:
        return None, "empty_final_action_map"

    allocated: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    action_by_unit: dict[str, str] = {}
    missing: list[str] = []
    used_ids: set[str] = set()
    for raw, action in actions.items():
        if action not in {"abstract", "obfuscate", "retain"}:
            continue
        candidates = _unit_candidates(source, raw)
        if not candidates:
            missing.append(raw)
            continue
        for index, original_unit in enumerate(candidates):
            unit = dict(original_unit)
            unit_id = str(unit.get("unit_id") or unit.get("id") or _stable_unit_id(sample_id, raw, index))
            if unit_id in used_ids:
                continue
            used_ids.add(unit_id)
            metadata = dict(unit.get("metadata") or {})
            unit["unit_id"] = unit_id
            unit["raw_content"] = raw
            unit["action"] = action
            unit["transformed_content"] = _replacement(unit, action)
            unit["visible_to_cloud"] = True
            unit["metadata"] = metadata
            allocated.append(unit)
            action_by_unit[unit_id] = action
            manifests.append({
                "unit_id": unit_id,
                "semantic_category": unit.get("semantic_category", "unknown"),
                "action": action,
                "emitted_text": unit["transformed_content"],
                "visible_to_cloud": True,
                "raw_content": raw,
            })

    if not allocated:
        return None, "no_action_map_entities_matched_input_units"
    if missing:
        # Keep the row auditable but report that some baseline entities were
        # not represented by the normalized input unit list.
        warning = "missing_entities:" + " | ".join(missing[:5])
    else:
        warning = None

    adapted = {
        "sample_id": sample_id,
        "dataset": source.get("dataset", "unknown"),
        "prompt": source.get("prompt", ""),
        "task": source.get("task", {}),
        "target_model": target_model,
        "information_units": source.get("information_units", []),
        "allocation_policy": {
            "allocated_units": allocated,
            "action_map": action_by_unit,
            "policy_name": "operationalize_baseline",
        },
        "cloud_observation": {
            "request_text": minimal,
            "emission_manifest": manifests,
        },
        "baseline_trace": {
            "stage": final.get("stage"),
            "selected_action_counts": final.get("selected_action_counts", {}),
            "frozen_entities": final.get("frozen_entities", []),
        },
    }
    return adapted, warning


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Same normalized 50x4 input used by MSI")
    parser.add_argument("--baseline-trace", required=True, help="Baseline search_trace.jsonl containing stage=final records")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-model", default="gpt-4.1-nano")
    parser.add_argument("--min-sensitive-units", type=int, default=1)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    sources = _load_input_rows(args.input)
    traces, _ = read_records(args.baseline_trace, strict=True)
    finals: dict[str, dict[str, Any]] = {
        str(record.get("item_id")): record
        for record in traces
        if record.get("stage") == "final" and record.get("item_id")
    }
    adapted_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for sample_id, source in sources.items():
        final = finals.get(sample_id)
        if final is None:
            skipped.append({"sample_id": sample_id, "skip_reason": "missing_baseline_final_record"})
            continue
        adapted, warning = _adapt_row(source, final, args.target_model)
        if adapted is None:
            skipped.append({"sample_id": sample_id, "skip_reason": warning})
            continue
        adapted_rows.append(adapted)
        if warning:
            warnings.append({"sample_id": sample_id, "warning": warning})

    attacks, gold, builder_skipped = build_recovery_dataset(
        adapted_rows,
        target_model_override=args.target_model,
        min_sensitive_units=args.min_sensitive_units,
        include_original_control=True,
        include_retain_control=True,
    )
    skipped.extend(builder_skipped)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "baseline_rows.jsonl", adapted_rows)
    write_jsonl(output / "attack_inputs.jsonl", attacks)
    write_jsonl(output / "gold_annotations.jsonl", gold)
    write_jsonl(output / "skipped.jsonl", skipped)
    write_jsonl(output / "warnings.jsonl", warnings)
    manifest = {
        "input": str(args.input),
        "baseline_trace": str(args.baseline_trace),
        "target_model": args.target_model,
        "source_rows": len(sources),
        "baseline_final_rows": len(finals),
        "adapted_rows": len(adapted_rows),
        "attack_inputs": len(attacks),
        "gold_annotations": len(gold),
        "skipped": len(skipped),
        "warnings": len(warnings),
        "datasets": sorted({str(row.get("dataset")) for row in adapted_rows}),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
