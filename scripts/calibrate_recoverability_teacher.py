#!/usr/bin/env python3
"""Fit primary Teacher temperatures and apply them to all Student partitions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibrate_recovery_probabilities import (
    _apply_to_rows,
    _rows,
    _validate_protocol,
    _variant_rows,
)
from te_msi.audit.prompt_builder import RECOVERY_PROMPT_VERSION
from te_msi.audit.recovery_calibration import (
    TEACHER_TEMPERATURE_ARTIFACT_VERSION,
    calibrate_recovery_channels,
)
from te_msi.audit.recoverability_gbt_split import PARTITIONS, infer_dataset
from te_msi.audit.utils import stable_hash


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _validate_partition(rows: list[dict], partition: str, split: dict) -> None:
    allowed = set(split.get(f"{partition}_sample_ids", []))
    unexpected = sorted({str(row.get("sample_id")) for row in rows} - allowed)
    if unexpected:
        raise ValueError(f"{partition} contains {len(unexpected)} samples outside the primary split")
    if not rows:
        raise ValueError(f"{partition} Teacher input is empty")


def _teacher_coverage(rows: list[dict]) -> dict:
    counts = {"targets": 0, "prior": 0, "target": 0, "observation": 0, "deterministic_observation": 0}
    for row in rows:
        for unit in ((row.get("audit_tie") or {}).get("unit_exposures") or []):
            attack = unit.get("recovery_attack") or {}
            if not attack:
                continue
            counts["targets"] += 1
            counts["deterministic_observation"] += int(bool(attack.get("deterministic_observation")))
            for channel in ("prior", "target", "observation"):
                if attack.get(f"calibrated_{channel}_closed_set_probability") is not None:
                    counts[channel] += 1
    total = counts["targets"]
    return {
        **counts,
        "coverage": {channel: counts[channel] / total if total else 0.0 for channel in ("prior", "target", "observation")},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for partition in PARTITIONS:
        parser.add_argument(f"--{partition.replace('_', '-')}", required=True)
    parser.add_argument("--split", default="configs/recoverability_gbt_primary_split_v1.json")
    parser.add_argument("--output", default="configs/recoverability_teacher_temperature_v1.json")
    parser.add_argument("--output-dir", default="outputs/recoverability_teacher_calibrated_v1")
    parser.add_argument("--teacher-model", default="/home/shenchenxi/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--model-revision", default="Qwen2.5-7B-Instruct-local")
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--locator-mode", default="request_only")
    parser.add_argument("--candidate-count", type=int, default=16)
    parser.add_argument("--min-support", type=int, default=50)
    args = parser.parse_args()

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    sources: dict[str, list[dict]] = {}
    for partition in PARTITIONS:
        path = getattr(args, partition)
        rows = _rows(path)
        _validate_partition(rows, partition, split)
        for row in rows:
            row["partition"] = partition
            row.setdefault("dataset", infer_dataset(row))
        sources[partition] = rows

    calibration_variants = _variant_rows(sources["teacher_calibration"])
    validation_variants = _variant_rows(sources["student_validation"])
    if not calibration_variants or not validation_variants:
        raise ValueError("Temperature fitting requires complete candidate score vectors")
    _validate_protocol(calibration_variants)
    _validate_protocol(validation_variants)
    configured_counts = {
        int(unit.get("recovery_attack", {}).get("configured_max_candidates", -1))
        for rows in sources.values()
        for row in rows
        for unit in ((row.get("audit_tie") or {}).get("unit_exposures") or [])
        if unit.get("recovery_attack")
    }
    if configured_counts != {args.candidate_count}:
        raise ValueError(f"Teacher configured candidate counts are {configured_counts}, expected {args.candidate_count}")

    artifact = calibrate_recovery_channels(
        calibration_variants,
        validation_variants,
        attacker_profile_id=args.attacker_profile,
        model_revision=args.model_revision,
        dataset_hash=stable_hash(split.get("dataset_hashes", {})),
        split_hash=str(split.get("split_hash")),
        min_support=args.min_support,
        artifact_version=TEACHER_TEMPERATURE_ARTIFACT_VERSION,
        use_dataset_hierarchy=True,
    )
    artifact.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "teacher_model": args.teacher_model,
        "teacher_model_revision": args.model_revision,
        "tokenizer": "AutoTokenizer(local_files_only=True)",
        "prompt_template_version": RECOVERY_PROMPT_VERSION,
        "scorer_version": "candidate_logprob_v2",
        "locator_mode": args.locator_mode,
        "candidate_count_policy": args.candidate_count,
        "temperature_fit_partition": "teacher_calibration",
        "heldout_diagnostic_partition": "student_validation",
        "student_test_used_for_fit": False,
        "source_counts": {partition: len(rows) for partition, rows in sources.items()},
    })
    artifact["artifact_hash"] = stable_hash(artifact)
    _write(Path(args.output), artifact)

    output_dir = Path(args.output_dir)
    calibrated_rows: list[dict] = []
    per_partition_coverage = {}
    for partition in PARTITIONS:
        calibrated = _apply_to_rows(sources[partition], artifact)
        for row in calibrated:
            row["partition"] = partition
            row.setdefault("dataset", infer_dataset(row))
        calibrated_rows.extend(calibrated)
        per_partition_coverage[partition] = _teacher_coverage(calibrated)
    destination = output_dir / "calibrated_teacher_results.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in calibrated_rows),
        encoding="utf-8",
    )
    summary = {
        "artifact": str(args.output),
        "artifact_hash": artifact["artifact_hash"],
        "temperature_fit_partition": "teacher_calibration",
        "student_test_used_for_fit": False,
        "partition_coverage": per_partition_coverage,
        "raw_calibration_metrics": artifact.get("raw_calibration_metrics"),
        "calibrated_calibration_metrics": artifact.get("calibration_metrics"),
        "raw_validation_metrics": artifact.get("raw_heldout_metrics"),
        "calibrated_validation_metrics": artifact.get("heldout_metrics"),
    }
    _write(output_dir / "calibration_summary.json", summary)
    report = [
        "# Recoverability Teacher Calibration v1",
        "",
        f"- Temperature fit partition: teacher_calibration",
        f"- Student test used for fitting: false",
        f"- Candidate count policy: {args.candidate_count}",
        f"- Artifact hash: `{artifact['artifact_hash']}`",
        "",
        "The three temperatures approximate the fixed closed-set Qwen Teacher protocol. They are not open-world probabilities.",
    ]
    (output_dir / "calibration_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
