#!/usr/bin/env python3
"""Build a PII-free, sample-balanced Student table from calibrated Teacher rows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.recoverability_gbt_split import infer_dataset
from te_msi.exposure.recoverability_features import (
    extract_recoverability_features_from_audit_row,
    feature_schema_artifact,
    validate_feature_columns,
)
from te_msi.exposure.recoverability_gbt_dataset import normalized_sample_weights, validate_training_row


def _read_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _teacher_index(path: str, *, progress: bool) -> tuple[dict[tuple[str, str], dict], Counter]:
    index: dict[tuple[str, str], dict] = {}
    partition_counts: Counter = Counter()
    with Path(path).open(encoding="utf-8") as handle:
        iterator = tqdm(handle, desc="Index calibrated Teacher", unit="rows", disable=not progress)
        for line in iterator:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row.get("sample_id")), str(row.get("policy_name")))
            units = {}
            for unit in ((row.get("audit_tie") or {}).get("unit_exposures") or []):
                attack = unit.get("recovery_attack") or {}
                if not attack:
                    continue
                labels = {
                    "label_p_prior": attack.get("calibrated_prior_closed_set_probability"),
                    "label_p_target": attack.get("calibrated_target_closed_set_probability"),
                    "label_p_obs": attack.get("calibrated_observation_closed_set_probability"),
                }
                if any(value is None for value in labels.values()):
                    raise ValueError(f"Calibrated Teacher label missing for {key}, unit={unit.get('unit_id')}")
                units[str(unit.get("unit_id"))] = {
                    **labels,
                    "teacher_outcomes": {
                        "prior_top1_success": attack.get("prior_top1_success"),
                        "target_top1_success": attack.get("target_channel_top1_success"),
                        "observation_top1_success": attack.get("observation_top1_success"),
                    },
                    "audit_unit": unit,
                }
            if units:
                partition = str(row.get("partition") or "unknown")
                index[key] = {"partition": partition, "dataset": row.get("dataset"), "units": units, "audit_tie": row.get("audit_tie")}
                partition_counts[partition] += len(units)
    return index, partition_counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, help="Calibrated Teacher JSONL")
    parser.add_argument("--policy-results", required=True, help="Original policy_results.jsonl")
    parser.add_argument("--candidate-universe", default="configs/recoverability_candidate_universe_v1.json")
    parser.add_argument("--output-dir", default="artifacts/recoverability_gbt_smoke_v1")
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    progress = not args.no_progress
    universe = _read_json(args.candidate_universe)
    teacher, teacher_partition_counts = _teacher_index(args.teacher, progress=progress)
    safe_rows: list[dict] = []
    matched_keys: set[tuple[str, str]] = set()
    with Path(args.policy_results).open(encoding="utf-8") as handle:
        iterator = tqdm(handle, desc="Extract safe features", unit="policy rows", disable=not progress)
        for line in iterator:
            if not line.strip():
                continue
            source = json.loads(line)
            key = (str(source.get("sample_id")), str(source.get("policy_name")))
            teacher_row = teacher.get(key)
            if teacher_row is None:
                continue
            matched_keys.add(key)
            audit = {"audit_tie": teacher_row["audit_tie"]}
            for unit_id, target in teacher_row["units"].items():
                channels = extract_recoverability_features_from_audit_row(
                    source, audit, unit_id=unit_id, candidate_universe=universe,
                    attacker_profile_id=args.attacker_profile,
                )
                evidence = channels["deterministic_evidence"]
                labels = {name: target[name] for name in ("label_p_prior", "label_p_target", "label_p_obs")}
                safe_rows.append({
                    "sample_id": key[0], "policy_name": key[1], "unit_id": unit_id,
                    "mention_id": unit_id, "partition": teacher_row["partition"],
                    "dataset": str(teacher_row.get("dataset") or infer_dataset(source)),
                    "feature_schema_version": channels["feature_schema_version"],
                    "prior_features": channels["prior_features"],
                    "target_features": channels["target_features"],
                    "observation_features": channels["observation_features"],
                    **labels,
                    "label_target_delta": labels["label_p_target"] - labels["label_p_prior"],
                    "label_context_delta": labels["label_p_obs"] - labels["label_p_target"],
                    "deterministic_target": evidence["target_exact_emitted"],
                    "deterministic_observation": evidence["raw_in_actual_request"] or evidence["same_entity_visible_elsewhere"],
                    "deterministic_evidence": evidence,
                    "teacher_outcomes": target["teacher_outcomes"],
                })
    missing = sorted(set(teacher) - matched_keys)
    if missing:
        raise ValueError(f"{len(missing)} Teacher policy rows were not found in policy results")
    failures = []
    for partition in {row["partition"] for row in safe_rows}:
        partition_rows = [row for row in safe_rows if row["partition"] == partition]
        for row, weight in zip(partition_rows, normalized_sample_weights(partition_rows)):
            row["sample_weight"] = weight
    for row in safe_rows:
        failures.extend(validate_training_row(row))
    schema = feature_schema_artifact()
    leakage = {
        "forbidden_feature_columns": {
            channel: validate_feature_columns(schema["channel_features"][channel])
            for channel in ("prior", "target", "observation")
        },
        "raw_text_feature_count": 0,
        "row_validation_failures": Counter(failures),
    }
    leakage["passed"] = not any(leakage["forbidden_feature_columns"].values()) and not failures
    if not leakage["passed"]:
        raise ValueError(f"Student dataset leakage/validity check failed: {leakage}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training_rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in safe_rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    _write_json(Path("configs/recoverability_gbt_feature_schema_v1.json"), schema)
    _write_json(output_dir / "leakage_check.json", leakage)
    partition_dataset_targets = Counter((row["partition"], row["dataset"]) for row in safe_rows)
    four_dataset_coverage = all(
        partition_dataset_targets[(partition, dataset)] > 0
        for partition in ("teacher_calibration", "student_train", "student_validation", "student_test")
        for dataset in ("medqa", "casehold", "sharegpt", "wildchat")
    )
    summary = {
        "status": "formal_dataset_candidate" if universe.get("configured_candidate_count") == 16 and four_dataset_coverage else "smoke",
        "rows": len(safe_rows),
        "samples": len({row["sample_id"] for row in safe_rows}),
        "policies": len({(row["sample_id"], row["policy_name"]) for row in safe_rows}),
        "partition_targets": Counter(row["partition"] for row in safe_rows),
        "dataset_targets": Counter(row["dataset"] for row in safe_rows),
        "four_dataset_partition_coverage": four_dataset_coverage,
        "teacher_partition_targets": teacher_partition_counts,
        "mean_train_weight": (
            sum(row["sample_weight"] for row in safe_rows if row["partition"] == "student_train")
            / max(1, sum(row["partition"] == "student_train" for row in safe_rows))
        ),
        "deterministic_target_rows": sum(row["deterministic_target"] for row in safe_rows),
        "deterministic_observation_rows": sum(row["deterministic_observation"] for row in safe_rows),
        "feature_schema_hash": schema["schema_hash"],
    }
    _write_json(output_dir / "dataset_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
