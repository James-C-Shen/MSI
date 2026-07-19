#!/usr/bin/env python
"""Convert normalized MSI benchmark rows to the baseline pipeline schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _convert(row: dict[str, Any], index: int) -> dict[str, Any]:
    pii_dict: dict[str, str] = {}
    variants_map: dict[str, list[str]] = {}
    redact_map: dict[str, str] = {}
    abstract_map: dict[str, str] = {}
    counters: dict[str, int] = {}
    for unit in row.get("information_units", []):
        metadata = unit.get("metadata") or {}
        if not metadata.get("baseline_entity"):
            continue
        raw = str(unit.get("raw_content", ""))
        if not raw:
            continue
        category = str(metadata.get("original_semantic_category") or unit.get("semantic_category") or "PII").upper()
        counters[category] = counters.get(category, 0) + 1
        pii_dict.setdefault(raw, category)
        variants_map.setdefault(raw, [raw])
        redact_map.setdefault(raw, str(metadata.get("baseline_redact") or f"[{category}{counters[category]}]"))
        abstract_map.setdefault(raw, str(metadata.get("baseline_abstract") or raw))

    sample_id = str(row.get("sample_id") or row.get("task", {}).get("task_id") or f"sample_{index}")
    prompt = str(row.get("prompt", ""))
    converted = dict(row)
    # The baseline runner uses a zero-based numeric index for filtering and
    # conversation_hash for the trace item_id.  Keep sample_id recoverable.
    converted.update({
        "index": index,
        "conversation_hash": sample_id,
        "original_message": prompt,
        "user_message": prompt,
        "pii_dict": pii_dict,
        "variants_map": variants_map,
        "redact_map": redact_map,
        "abstract_map": abstract_map,
    })
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [_convert(row, index) for index, row in enumerate(_read(args.input))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"input_rows": len(rows), "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
