#!/usr/bin/env python
"""Summarize P0 actions with the frozen, deduplicated baseline-PII denominator.

LOCAL and OBFUSCATE are reported separately and together as REDACT-equivalent.
Missing allocations are deliberately counted as RETAIN: a method may not
improve its rate merely by omitting IUs.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _is_baseline_entity(unit: dict[str, Any]) -> bool:
    metadata = unit.get("metadata") if isinstance(unit.get("metadata"), dict) else {}
    return bool(metadata.get("baseline_entity", True))


def _item_key(unit: dict[str, Any]) -> str:
    return str(unit.get("entity_group_id") or unit.get("mention_id") or unit.get("id") or unit.get("uid") or unit.get("raw_content"))


def _method_rows(paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in paths:
        for row in _read_jsonl(path):
            if row.get("status", "ok") != "ok":
                continue
            method = str(row.get("policy_name") or "unknown")
            grouped[method].append(row)
    return grouped


def _action_for_item(units: list[dict[str, Any]], allocated: dict[str, dict[str, Any]]) -> str:
    # Resolve duplicate mentions conservatively: any more cloud-visible
    # occurrence controls the entity-level action in the frozen denominator.
    action_rank = {"local": 0, "obfuscate": 1, "abstract": 2, "retain": 3}
    selected = "retain"  # frozen/missing units count as retain by definition.
    found = False
    for unit in units:
        unit_id = str(unit.get("id", unit.get("uid", "")))
        candidate = allocated.get(unit_id)
        if candidate is None:
            continue
        action = str(candidate.get("action") or "retain").lower()
        if action not in action_rank:
            action = "retain"
        if not found or action_rank[action] > action_rank[selected]:
            selected = action
        found = True
    return selected


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    per_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    seen: set[tuple[str, str]] = set()
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        allocated = {
            str(unit.get("unit_id", unit.get("id", ""))): unit
            for unit in ((row.get("allocation_policy") or {}).get("allocated_units") or [])
        }
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for unit in row.get("information_units") or []:
            if _is_baseline_entity(unit):
                grouped[_item_key(unit)].append(unit)
        for item, item_units in grouped.items():
            key = (sample_id, item)
            if key in seen:
                raise ValueError(f"Duplicate frozen PII item in method output: {key}")
            seen.add(key)
            action = _action_for_item(item_units, allocated)
            dataset = str(row.get("dataset") or "unknown")
            counts[action] += 1
            per_dataset[dataset][action] += 1
            if action in {"local", "obfuscate"}:
                counts["redact"] += 1
                per_dataset[dataset]["redact"] += 1

    def render(counter: Counter[str]) -> dict[str, Any]:
        denominator = sum(counter[action] for action in ("local", "obfuscate", "abstract", "retain"))
        return {
            "complete_frozen_pii_denominator": denominator,
            "local_count": counter["local"],
            "obfuscate_count": counter["obfuscate"],
            "redact_count": counter["redact"],
            "abstract_count": counter["abstract"],
            "retain_count": counter["retain"],
            "local_rate": counter["local"] / denominator if denominator else None,
            "obfuscate_rate": counter["obfuscate"] / denominator if denominator else None,
            "redact_rate": counter["redact"] / denominator if denominator else None,
            "abstract_rate": counter["abstract"] / denominator if denominator else None,
            "retain_rate": counter["retain"] / denominator if denominator else None,
        }

    return {
        "action_denominator": "deduplicated_frozen_baseline_pii_items; missing_allocation=retain",
        "overall": render(counts),
        "by_dataset": {dataset: render(counter) for dataset, counter in sorted(per_dataset.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="One or more method JSONL outputs")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()
    summary = {method: _summarize(rows) for method, rows in sorted(_method_rows([Path(path) for path in args.inputs]).items())}
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_rows = []
    for method, payload in summary.items():
        for dataset, values in [("all", payload["overall"]), *payload["by_dataset"].items()]:
            csv_rows.append({"method": method, "dataset": dataset, **values})
    with Path(args.output_csv).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]) if csv_rows else ["method", "dataset"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
