#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.candidate_pools import CandidatePoolBuilder, write_candidate_pool


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local Audit-TIE attack candidate pools")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-global-per-category", type=int, default=512)
    parser.add_argument("--synthetic-name-count", type=int, default=50)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--leakage-safe-split", action="store_true")
    parser.add_argument("--calibration-ratio", type=float, default=0.7)
    parser.add_argument("--split-output", default="configs/recoverability_audit_split_v2.json")
    args = parser.parse_args()
    rows = _read_jsonl(Path(args.input))
    builder = CandidatePoolBuilder(args.seed, args.max_global_per_category, args.synthetic_name_count)
    if args.leakage_safe_split:
        split_result = builder.build_split(
            rows, calibration_ratio=args.calibration_ratio, source_file=args.input,
        )
        pool = split_result["calibration_pool"]
        split_path = Path(args.split_output)
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(
            json.dumps(split_result["split_artifact"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        pool = builder.build(rows, source_file=args.input)
    if args.strict and not pool["categories"].get("diagnosis"):
        raise SystemExit("No diagnosis candidates were found")
    write_candidate_pool(args.output, pool)
    print(json.dumps({"output": args.output, **pool["metadata"],
                      "category_sizes": {key: len(value) for key, value in pool["categories"].items()}}, indent=2))


if __name__ == "__main__":
    main()
