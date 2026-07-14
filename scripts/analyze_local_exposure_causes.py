#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    output, counts = [], Counter()
    for row in rows:
        units = {str(unit.get("unit_id")): unit for unit in row.get("allocation_policy", {}).get("allocated_units", [])}
        for cause in row.get("local_exposure_causes", []):
            unit = units.get(str(cause.get("unit_id")), {})
            leak_class = str(cause.get("leak_class", "unknown"))
            counts[leak_class] += 1
            raw = str(unit.get("raw_content", ""))
            output.append({
                "sample_id": row.get("sample_id"), "policy": row.get("policy_name"),
                "unit_id": cause.get("unit_id"), "mention_id": cause.get("mention_id"),
                "entity_group_id": cause.get("entity_group_id"), "category": unit.get("semantic_category"),
                "action": unit.get("action"), "raw_hash": hashlib.sha256(raw.encode()).hexdigest()[:16],
                "source_span": unit.get("span"), "leak_class": leak_class,
                "explaining_unit_ids": cause.get("explaining_unit_ids", []),
                "overlap_component_id": unit.get("metadata", {}).get("overlap_resolution", {}).get("overlap_component_id"),
                "request_excerpt_redacted": None, "confidence": cause.get("confidence"), "notes": cause.get("notes", []),
                "exposure_origin": cause.get("exposure_origin"),
            })
    with Path(args.out).open("w", encoding="utf-8") as handle:
        for item in output:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    Path(args.summary).write_text(json.dumps({"total": len(output), "class_counts": dict(counts)}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
