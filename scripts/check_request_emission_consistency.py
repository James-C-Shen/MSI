#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.pipeline.request_emission import validate_request_emission_consistency


def load_rows(path: str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    value = json.loads(text)
    return value if isinstance(value, list) else value.get("policy_results", value.get("rows", [value]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    reports = []
    for row in load_rows(args.input):
        report = validate_request_emission_consistency(row.get("allocation_policy", {}), str(row.get("minimal_cloud_request", "")), row.get("request_emission_manifest", []))
        reports.append({"sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"), **report})
    summary = {"rows": len(reports), "valid_rows": sum(item["valid"] for item in reports), "hard_failures": sum(len(item["hard_failures"]) for item in reports), "reports": reports}
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if args.strict and summary["hard_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
