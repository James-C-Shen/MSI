#!/usr/bin/env python
"""Summarize selected-policy action proportions from TE-MSI search JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.allocation.actions import InformationAction, normalize_action


ACTIONS = tuple(action.value for action in InformationAction)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _selected_actions(row: dict[str, Any]) -> list[str]:
    policy = row.get("allocation_policy") or {}
    units = policy.get("allocated_units") or []
    return [normalize_action(unit.get("action")).value for unit in units]


def _group_summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    counts: Counter[str] = Counter()
    rows_with_policy = 0
    for row in rows:
        actions = _selected_actions(row)
        if actions:
            rows_with_policy += 1
            counts.update(actions)
    total_units = sum(counts.values())
    action_counts = {action: int(counts[action]) for action in ACTIONS}
    action_proportions = {
        action: (counts[action] / total_units if total_units else None)
        for action in ACTIONS
    }
    local_count = counts[InformationAction.LOCAL.value]
    return {
        "samples": len(rows),
        "samples_with_selected_policy": rows_with_policy,
        "total_information_units": total_units,
        "action_counts": action_counts,
        "action_proportions": action_proportions,
        "local_action_rate": local_count / total_units if total_units else None,
        "cloud_participation_rate": (total_units - local_count) / total_units if total_units else None,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [
        row for row in rows
        if row.get("status", "ok") == "ok" and isinstance(row.get("allocation_policy"), dict)
    ]
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_status: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset_status: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in usable:
        dataset = str(row.get("dataset") or "unknown").lower()
        msi_status = str(row.get("msi_status") or "legacy_unknown").lower()
        by_dataset[dataset].append(row)
        by_status[msi_status].append(row)
        by_dataset_status[(dataset, msi_status)].append(row)
    return {
        "action_denominator": "selected_policy_information_units",
        "input_rows": len(rows),
        "usable_rows": len(usable),
        "overall": _group_summary(usable),
        "by_dataset": {
            key: _group_summary(value) for key, value in sorted(by_dataset.items())
        },
        "by_msi_status": {
            key: _group_summary(value) for key, value in sorted(by_status.items())
        },
        "by_dataset_and_msi_status": {
            f"{dataset}/{status}": _group_summary(value)
            for (dataset, status), value in sorted(by_dataset_status.items())
        },
    }


def _csv_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    groups = [("overall", "all", summary["overall"])]
    groups.extend(("dataset", key, value) for key, value in summary["by_dataset"].items())
    groups.extend(("msi_status", key, value) for key, value in summary["by_msi_status"].items())
    groups.extend(
        ("dataset_and_msi_status", key, value)
        for key, value in summary["by_dataset_and_msi_status"].items()
    )
    for group_type, group, payload in groups:
        for action in ACTIONS:
            rows.append({
                "group_type": group_type,
                "group": group,
                "samples": payload["samples"],
                "total_information_units": payload["total_information_units"],
                "action": action,
                "count": payload["action_counts"][action],
                "proportion": payload["action_proportions"][action],
                "local_action_rate": payload["local_action_rate"],
                "cloud_participation_rate": payload["cloud_participation_rate"],
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="search_results.jsonl")
    parser.add_argument("--output", required=True, help="Output JSON summary")
    parser.add_argument("--csv", default=None, help="Optional long-form CSV output")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    csv_path = Path(args.csv) if args.csv else None
    summary = summarize_rows(_read_jsonl(input_path))
    summary["input"] = str(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows = _csv_rows(summary)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
