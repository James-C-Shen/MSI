#!/usr/bin/env python3
"""Build a calibration+train Teacher pool and a PII-free online universe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.candidate_pools import CandidatePoolBuilder, write_candidate_pool
from te_msi.audit.recoverability_candidate_universe import build_candidate_universe


def _selected_rows(path: Path, allowed_ids: set[str], *, no_progress: bool) -> list[dict]:
    selected: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(tqdm(handle, desc="Build Teacher pool", unit="row", disable=no_progress), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL line {line_number}: {exc}") from exc
            sample_id = str(row.get("sample_id") or "")
            if sample_id not in allowed_ids:
                continue
            previous = selected.get(sample_id)
            if previous is None or str(row.get("policy_name")) == "all_retain":
                selected[sample_id] = row
    missing = allowed_ids - set(selected)
    if missing:
        raise ValueError(f"Candidate pool source is missing {len(missing)} selected samples")
    return [selected[sample_id] for sample_id in sorted(selected)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--split", default="configs/recoverability_gbt_primary_split_v1.json")
    parser.add_argument("--pool-output", default="outputs/recoverability_gbt_teacher_v1/candidate_pool.json")
    parser.add_argument("--universe-output", default="configs/recoverability_candidate_universe_v1.json")
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--candidate-count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    calibration = set(split.get("teacher_calibration_sample_ids", []))
    train = set(split.get("student_train_sample_ids", []))
    heldout = set(split.get("student_validation_sample_ids", [])) | set(split.get("student_test_sample_ids", []))
    if (calibration | train) & heldout:
        raise ValueError("Candidate decoy source overlaps student validation/test")
    rows = _selected_rows(Path(args.input), calibration | train, no_progress=args.no_progress)
    pool = CandidatePoolBuilder(seed=args.seed).build(rows, source_file=args.input)
    pool["version"] = "recoverability_candidate_pool_gbt_v1"
    pool["metadata"].update({
        "pool_version": pool["version"],
        "source_split": "teacher_calibration+student_train",
        "source_partitions": ["teacher_calibration", "student_train"],
        "source_sample_count": len(rows),
        "split_hash": split.get("split_hash"),
        "configured_candidate_count": args.candidate_count,
        "attacker_profile_id": args.attacker_profile,
        "decoy_selection_strategy": "same_category_primary_calibration_and_train_only",
    })
    pool_path = Path(args.pool_output)
    write_candidate_pool(pool_path, pool)
    universe = build_candidate_universe(
        pool,
        attacker_profile_id=args.attacker_profile,
        configured_candidate_count=args.candidate_count,
        split_hash=str(split.get("split_hash")),
    )
    universe_path = Path(args.universe_output)
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(json.dumps(universe, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "pool_output": str(pool_path),
        "universe_output": str(universe_path),
        "source_sample_count": len(rows),
        "heldout_source_count": 0,
        "pool_hash": universe["pool_hash"],
        "universe_hash": universe["universe_hash"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
