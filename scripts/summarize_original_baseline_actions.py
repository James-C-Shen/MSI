#!/usr/bin/env python
"""Summarize strict original-baseline redact/abstract/retain actions."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(path: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    seen: set[tuple[str, str]] = set()
    rows = _read(path)
    for row in rows:
        if row.get("status", "ok") != "ok":
            continue
        sample_id = str(row.get("sample_id") or "")
        action_map = ((row.get("allocation_policy") or {}).get("action_map") or {})
        if not isinstance(action_map, dict):
            raise ValueError(f"{sample_id} has no allocation_policy.action_map")
        baseline = row.get("baseline") or {}
        # The runner emits one explicit action for every frozen pii_dict key.
        keys = list((baseline.get("pii_dict") or {}).keys())
        if not keys:
            keys = list(action_map)
        dataset = str(row.get("dataset") or "unknown").lower()
        for key in keys:
            marker = (sample_id, str(key))
            if marker in seen:
                raise ValueError(f"Duplicate frozen baseline item {marker}")
            seen.add(marker)
            action = str(action_map.get(key, "retain")).lower()
            if action not in {"redact", "abstract", "retain"}:
                action = "retain"
            counts[action] += 1
            by_dataset[dataset][action] += 1

    def render(counter: Counter[str]) -> dict[str, Any]:
        denominator = sum(counter[action] for action in ("redact", "abstract", "retain"))
        return {
            "deduplicated_frozen_pii_denominator": denominator,
            **{f"{action}_count": counter[action] for action in ("redact", "abstract", "retain")},
            **{
                f"{action}_rate": counter[action] / denominator if denominator else None
                for action in ("redact", "abstract", "retain")
            },
        }

    return {
        "input": str(path),
        "action_denominator": "deduplicated frozen baseline pii_dict keys; missing action=retain",
        "rows": len(rows),
        "overall": render(counts),
        "by_dataset": {dataset: render(counter) for dataset, counter in sorted(by_dataset.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()
    result = summarize(Path(args.input))
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
