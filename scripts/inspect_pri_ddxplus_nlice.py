#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect prepared Pri-Ddxplus_NLICE JSONL")
    parser.add_argument("--input", required=True)
    parser.add_argument("--show", type=int, default=3)
    args = parser.parse_args()
    records = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {
        "records": len(records),
        "unique_ids": len({row.get("sample_id") for row in records}),
        "identity_augmented": sum(bool(row.get("augmentation", {}).get("identity_augmented")) for row in records),
        "diagnoses": Counter(row.get("gold", {}).get("correct_answer") for row in records).most_common(20),
        "invalid": sum(not row.get("clinical_prompt") or not row.get("gold", {}).get("options") for row in records),
        "examples": records[: args.show],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
