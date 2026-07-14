#!/usr/bin/env python3
"""Build the four-dataset primary Recoverability GBT split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.recoverability_gbt_split import build_primary_split, validate_primary_split


def _read_sample_rows(path: Path, *, no_progress: bool) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        progress = tqdm(handle, desc="Read split source", unit="row", disable=no_progress)
        for line_number, line in enumerate(progress, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL line {line_number}: {exc}") from exc
            sample_id = str(value.get("sample_id") or "")
            if sample_id in seen:
                continue
            seen.add(sample_id)
            rows.append({"sample_id": sample_id, "dataset": str(value.get("dataset") or "")})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="configs/recoverability_gbt_primary_split_v1.json")
    parser.add_argument("--seed", default="recoverability-gbt-v1")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    artifact = build_primary_split(_read_sample_rows(Path(args.input), no_progress=args.no_progress), seed=args.seed)
    validation = validate_primary_split(artifact)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **validation, "per_dataset_counts": artifact["per_dataset_counts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
