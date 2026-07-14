#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.exposure.entity_direct import compare_mention_entity_exposure


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    reports = [{"sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"), **compare_mention_entity_exposure(row.get("fast_tie", {}).get("unit_exposures", []))} for row in rows]
    mention_count = sum(item["mention_count"] for item in reports)
    entity_count = sum(item["entity_count"] for item in reports)
    duplicate_entity_count = sum(item["duplicate_entity_count"] for item in reports)
    mention_direct_sum = sum(item["mention_mean_direct_visibility"] * item["mention_count"] for item in reports)
    entity_direct_sum = sum(item["entity_mean_direct_visibility"] * item["entity_count"] for item in reports)
    mention_mean = mention_direct_sum / mention_count if mention_count else 0.0
    entity_mean = entity_direct_sum / entity_count if entity_count else 0.0
    repeated_mention_ratio = (mention_count - entity_count) / mention_count if mention_count else 0.0
    result = {
        "rows": len(reports),
        "mention_count": mention_count,
        "entity_count": entity_count,
        "duplicate_entity_count": duplicate_entity_count,
        "repeated_mention_count": mention_count - entity_count,
        "mention_mean_direct_visibility": mention_mean,
        "entity_mean_direct_visibility": entity_mean,
        "mention_entity_direct_delta": mention_mean - entity_mean,
        "repeated_mention_ratio": repeated_mention_ratio,
        "repeated_entity_overcount_ratio": repeated_mention_ratio,
        "reports": reports,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
