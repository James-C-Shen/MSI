#!/usr/bin/env python3
"""Fit hierarchical Teacher temperatures from compact calibration shards."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.compact_teacher_store import iter_temperature_records
from te_msi.audit.recovery_calibration import TEACHER_TEMPERATURE_ARTIFACT_VERSION, calibrate_recovery_channels
from te_msi.audit.utils import stable_hash


def _fit_rows(root: Path) -> list[dict]:
    rows = []
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for record in iter_temperature_records(dataset_dir):
            if record["deterministic"]:
                continue
            rows.append({
                **record, "variant": record["channel"],
                "logits": record["scores"], "mean_logprobs": record["scores"],
                "target_index": record["correct_index"],
            })
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-calibration-root", required=True)
    parser.add_argument(
        "--validation-root",
        help="Optional diagnostics only; never used to fit temperatures",
    )
    parser.add_argument("--output", default="configs/recoverability_teacher_temperature_v1.json")
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--split-hash", required=True)
    parser.add_argument("--candidate-count", type=int, default=16)
    parser.add_argument("--min-support", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    calibration_rows = _fit_rows(Path(args.teacher_calibration_root))
    validation_rows = _fit_rows(Path(args.validation_root)) if args.validation_root else []
    if not calibration_rows:
        raise SystemExit("Compact teacher_calibration root must contain scoreable rows")
    if {row["candidate_count"] for row in calibration_rows} - set(range(1, args.candidate_count + 1)):
        raise SystemExit("Compact calibration candidate count exceeds configured policy")
    fit_row_ids_hash = stable_hash(sorted(row["row_id"] for row in calibration_rows))
    output = Path(args.output)
    if args.resume and output.is_file():
        existing = json.loads(output.read_text(encoding="utf-8"))
        compatible = (
            existing.get("temperature_fit_row_ids_hash") == fit_row_ids_hash
            and existing.get("model_revision") == args.model_revision
            and existing.get("split_hash") == args.split_hash
            and int(existing.get("candidate_count_policy", 0)) == args.candidate_count
            and existing.get("attacker_profile_id") == args.attacker_profile
        )
        if not compatible:
            raise SystemExit(f"Existing Temperature artifact is incompatible with resume: {output}")
        print(json.dumps({"output": str(output), "artifact_hash": existing.get("artifact_hash"), "resumed": True}, indent=2))
        return 0
    artifact = calibrate_recovery_channels(
        calibration_rows, validation_rows,
        attacker_profile_id=args.attacker_profile, model_revision=args.model_revision,
        dataset_hash=stable_hash(sorted({row["row_id"] for row in calibration_rows})),
        split_hash=args.split_hash, min_support=args.min_support,
        artifact_version=TEACHER_TEMPERATURE_ARTIFACT_VERSION,
        use_dataset_hierarchy=True,
    )
    artifact.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "candidate_count_policy": args.candidate_count,
        "temperature_fit_partition": "teacher_calibration",
        "heldout_diagnostic_partition": "student_validation" if args.validation_root else None,
        "student_test_used_for_fit": False,
        "compact_format_version": "recoverability_teacher_compact_v1",
        "calibration_score_rows": len(calibration_rows),
        "validation_diagnostic_score_rows": len(validation_rows),
        "temperature_fit_row_ids_hash": fit_row_ids_hash,
    })
    artifact["artifact_hash"] = stable_hash(artifact)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "artifact_hash": artifact["artifact_hash"], "fit_rows": len(calibration_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
