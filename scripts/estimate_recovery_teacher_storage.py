#!/usr/bin/env python3
"""Measure compact shards and enforce a conservative formal-run disk budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.compact_teacher_store import (
    RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
    teacher_done_paths,
    validate_done_marker,
)


GIB = 1024 ** 3


def estimate_storage(
    compact_root: Path,
    *,
    projected_targets: int,
    available_disk_bytes: int,
    original_estimated_bytes: int,
    feature_bytes_per_target: int = 1024,
    label_bytes_per_target: int = 128,
) -> dict:
    done_paths = teacher_done_paths(compact_root, recursive=True)
    if not done_paths:
        raise ValueError(f"No completed compact shards below {compact_root}")
    targets = score_bytes = metadata_bytes = candidate_bytes = 0
    measured_label_bytes = measured_feature_bytes = 0
    shard_totals = []
    failures = []
    coverage = {
        "datasets": set(), "actions": set(), "candidate_counts": set(),
        "deterministic": 0, "non_deterministic": 0, "target_injected": 0,
    }
    import gzip
    for done_path in done_paths:
        validation = validate_done_marker(done_path)
        if not validation["valid"]:
            failures.append({"path": str(done_path), "failures": validation["failures"]}); continue
        done = validation["done"]
        count = int(done["completed_target_count"])
        targets += count
        score_bytes += int(done["scores_size_bytes"])
        metadata_bytes += int(done["metadata_size_bytes"])
        candidate_bytes += int(done["candidate_size_bytes"])
        shard_totals.append(int(done["scores_size_bytes"]) + int(done["metadata_size_bytes"]) + int(done["candidate_size_bytes"]))
        shard_id = int(done["shard_id"])
        label = done_path.parent / f"shard_{shard_id:06d}.labels.npz"
        feature = done_path.parent / f"shard_{shard_id:06d}.features.jsonl.gz"
        measured_label_bytes += label.stat().st_size if label.is_file() else 0
        measured_feature_bytes += feature.stat().st_size if feature.is_file() else 0
        with gzip.open(done_path.parent / done["metadata_file"], "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                coverage["datasets"].add(row.get("dataset")); coverage["actions"].add(row.get("action"))
                coverage["candidate_counts"].add(row.get("actual_candidate_count"))
                if row.get("deterministic_observation"): coverage["deterministic"] += 1
                else: coverage["non_deterministic"] += 1
                coverage["target_injected"] += int(bool(row.get("target_injected_for_evaluation")))
    if failures or targets == 0:
        raise ValueError(f"Compact measurement contains invalid shards: {failures}")
    score_bpt = score_bytes / targets
    metadata_bpt = metadata_bytes / targets
    candidate_bpt = candidate_bytes / targets
    core_bpt = score_bpt + metadata_bpt + candidate_bpt
    persistent_core = int(core_bpt * projected_targets)
    measured_label_bpt = measured_label_bytes / targets if measured_label_bytes else float(label_bytes_per_target)
    measured_feature_bpt = measured_feature_bytes / targets if measured_feature_bytes else float(feature_bytes_per_target)
    labels = int(measured_label_bpt * projected_targets)
    features = int(measured_feature_bpt * projected_targets)
    private_files = sum(path.stat().st_size for path in (compact_root / "private").glob("*.gz")) if (compact_root / "private").exists() else 0
    persistent_output = persistent_core + labels + features + private_files
    one_shard_temp = max(shard_totals) * 2
    calibration_temp = max(labels, 64 * 1024 * 1024)
    feature_temp = max(features, 64 * 1024 * 1024)
    safety_margin = max(int(persistent_output * 0.20), 5 * GIB)
    required_peak = persistent_output + one_shard_temp + calibration_temp + feature_temp + safety_margin
    compact_estimated = persistent_output
    result = {
        "format_version": RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
        "measurement": {
            "completed_shards": len(done_paths), "measured_targets": targets,
            "score_bytes": score_bytes, "metadata_bytes": metadata_bytes,
            "candidate_id_bytes": candidate_bytes,
            "score_bytes_per_target": score_bpt,
            "metadata_bytes_per_target": metadata_bpt,
            "candidate_id_bytes_per_target": candidate_bpt,
            "total_core_bytes_per_target": core_bpt,
            "label_bytes_per_target": measured_label_bpt,
            "feature_bytes_per_target": measured_feature_bpt,
            "debug_bytes_per_target": private_files / targets,
            "largest_shard_bytes": max(shard_totals),
        },
        "coverage": {
            "datasets": sorted(value for value in coverage["datasets"] if value),
            "actions": sorted(value for value in coverage["actions"] if value),
            "actual_candidate_counts": sorted(value for value in coverage["candidate_counts"] if value is not None),
            "deterministic_observation_targets": coverage["deterministic"],
            "non_deterministic_observation_targets": coverage["non_deterministic"],
            "target_injected_for_evaluation_targets": coverage["target_injected"],
        },
        "projection": {
            "projected_targets": projected_targets,
            "original_estimated_bytes": original_estimated_bytes,
            "compact_estimated_bytes": compact_estimated,
            "reduction_ratio": original_estimated_bytes / compact_estimated if compact_estimated else None,
            "persistent_output_bytes": persistent_output,
            "one_shard_temporary_bytes": one_shard_temp,
            "calibration_temporary_bytes": calibration_temp,
            "feature_temporary_bytes": feature_temp,
            "safety_margin_bytes": safety_margin,
            "required_peak_bytes": required_peak,
            "available_disk_bytes": available_disk_bytes,
            "disk_budget_pass": available_disk_bytes >= required_peak,
            "additional_bytes_required": max(0, required_peak - available_disk_bytes),
        },
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact-root", required=True)
    parser.add_argument("--output-dir", default="outputs/recoverability_teacher_c16_compact_v1")
    parser.add_argument("--projected-targets", type=int, default=30835)
    parser.add_argument("--original-estimated-bytes", type=int, default=int(18.6 * GIB))
    parser.add_argument("--feature-bytes-per-target", type=int, default=1024)
    parser.add_argument("--label-bytes-per-target", type=int, default=128)
    parser.add_argument("--require-representative-coverage", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = estimate_storage(
        Path(args.compact_root), projected_targets=args.projected_targets,
        available_disk_bytes=shutil.disk_usage(output).free,
        original_estimated_bytes=args.original_estimated_bytes,
        feature_bytes_per_target=args.feature_bytes_per_target,
        label_bytes_per_target=args.label_bytes_per_target,
    )
    coverage = result["coverage"]
    representative = (
        set(coverage["datasets"]) == {"medqa", "casehold", "sharegpt", "wildchat"}
        and {"local", "retain", "abstract", "obfuscate"}.issubset(coverage["actions"])
        and coverage["deterministic_observation_targets"] > 0
        and coverage["non_deterministic_observation_targets"] > 0
        and any(count < 16 for count in coverage["actual_candidate_counts"])
        and coverage["target_injected_for_evaluation_targets"] > 0
    )
    result["representative_coverage_pass"] = representative
    result["formal_run_gate_pass"] = result["projection"]["disk_budget_pass"] and (
        representative or not args.require_representative_coverage
    )
    (output / "storage_dry_run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    projection, measurement = result["projection"], result["measurement"]
    report = [
        "# Compact Recoverability Teacher storage dry run", "",
        f"- Measured targets: {measurement['measured_targets']}",
        f"- Core bytes/target: {measurement['total_core_bytes_per_target']:.2f}",
        f"- Original estimate: {projection['original_estimated_bytes']} bytes",
        f"- Compact persistent estimate: {projection['compact_estimated_bytes']} bytes",
        f"- Reduction ratio: {projection['reduction_ratio']:.2f}x",
        f"- Required peak bytes: {projection['required_peak_bytes']}",
        f"- Available disk bytes: {projection['available_disk_bytes']}",
        f"- Disk budget pass: {str(projection['disk_budget_pass']).lower()}",
        f"- Representative coverage pass: {str(representative).lower()}",
        f"- Formal run gate pass: {str(result['formal_run_gate_pass']).lower()}",
    ]
    (output / "storage_dry_run.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["formal_run_gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
