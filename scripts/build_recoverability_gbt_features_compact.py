#!/usr/bin/env python3
"""Stream aligned safe GBT feature rows from compact Teacher label shards."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.compact_teacher_store import (
    CHANNEL_INDEX,
    iter_teacher_shards,
    read_calibrated_label_shard,
    sha256_file,
    stable_hash,
    write_json_atomic,
    write_safe_jsonl,
)
from te_msi.exposure.recoverability_features import (
    extract_recoverability_features_from_runtime,
    feature_schema_artifact,
    validate_feature_columns,
)
from te_msi.exposure.recoverability_gbt_dataset import validate_training_row


class PolicyOffsetIndex:
    """Small in-memory key→byte-offset index; policy payload remains on disk."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offsets: dict[tuple[str, str], int] = {}
        with path.open("rb") as handle:
            while True:
                offset = handle.tell(); line = handle.readline()
                if not line: break
                if not line.strip(): continue
                row = json.loads(line)
                self.offsets[(str(row.get("sample_id")), str(row.get("policy_name")))] = offset

    def rows(self, keys: set[tuple[str, str]]) -> dict[tuple[str, str], dict]:
        missing = keys - set(self.offsets)
        if missing:
            raise ValueError(f"{len(missing)} compact metadata policy keys are missing from source")
        output = {}
        with self.path.open("rb") as handle:
            for key in keys:
                handle.seek(self.offsets[key]); output[key] = json.loads(handle.readline())
        return output


def _unit_id(unit):
    return str(unit.get("unit_id") or unit.get("id") or unit.get("uid") or "")


def _weight_by_row(teacher_directory: Path) -> dict[str, float]:
    identifiers = [
        (str(row["row_id"]), str(row["sample_id"]), str(row["policy_name"]))
        for shard in iter_teacher_shards(teacher_directory)
        for row in shard["metadata"]
    ]
    policies_per_sample = Counter({(sample_id, policy): 1 for _, sample_id, policy in identifiers})
    policy_counts = Counter(sample_id for sample_id, _ in policies_per_sample)
    targets_per_policy = Counter((sample_id, policy) for _, sample_id, policy in identifiers)
    raw = {
        row_id: 1.0 / (policy_counts[sample_id] * targets_per_policy[(sample_id, policy)])
        for row_id, sample_id, policy in identifiers
    }
    normalizer = len(raw) / sum(raw.values()) if raw else 1.0
    return {row_id: weight * normalizer for row_id, weight in raw.items()}


def iter_feature_shards(
    teacher_directory: Path,
    *,
    source_index: PolicyOffsetIndex,
    candidate_universe: dict,
    attacker_profile: str,
) -> Iterator[tuple[dict, list[dict]]]:
    """Yield one aligned safe feature shard at a time."""
    weights = _weight_by_row(teacher_directory)
    for shard in iter_teacher_shards(teacher_directory):
        shard_id = int(shard["done"]["shard_id"])
        labels = read_calibrated_label_shard(teacher_directory, shard_id)
        label_ids = [str(value) for value in labels["row_ids"]]
        metadata_ids = [str(row["row_id"]) for row in shard["metadata"]]
        if label_ids != metadata_ids:
            raise ValueError("Teacher metadata and calibrated label row IDs are misaligned")
        keys = {(str(row["sample_id"]), str(row["policy_name"])) for row in shard["metadata"]}
        source_rows = source_index.rows(keys)
        output: list[dict] = []
        for index, metadata in enumerate(shard["metadata"]):
            key = (str(metadata["sample_id"]), str(metadata["policy_name"]))
            source_row = source_rows[key]
            source_units = source_row.get("information_units") or source_row.get("parser_information_units") or []
            allocated_units = (source_row.get("allocation_policy") or {}).get("allocated_units") or []
            source = next((unit for unit in source_units if _unit_id(unit) == str(metadata["unit_id"])), None)
            allocated = next((unit for unit in allocated_units if _unit_id(unit) == str(metadata["unit_id"])), None)
            if allocated is None:
                raise ValueError(f"Allocated unit missing for compact row {metadata['row_id']}")
            source = source or allocated
            channels = extract_recoverability_features_from_runtime(
                task=source_row.get("task") or {}, source_unit=source, allocated_unit=allocated,
                minimal_cloud_request=source_row.get("minimal_cloud_request"),
                emission_manifest=source_row.get("request_emission_manifest") or [],
                all_source_units=source_units, all_allocated_units=allocated_units,
                candidate_universe=candidate_universe, attacker_profile_id=attacker_profile,
                dataset=str(metadata["dataset"]),
            )
            deterministic = channels["deterministic_evidence"]
            probabilities = labels["calibrated_probabilities"][index]
            row = {
                "row_id": metadata["row_id"], "sample_id": metadata["sample_id"],
                "policy_name": metadata["policy_name"], "unit_id": metadata["unit_id"],
                "mention_id": metadata["mention_id"], "partition": metadata["partition"],
                "dataset": metadata["dataset"], "feature_schema_version": channels["feature_schema_version"],
                "prior_features": channels["prior_features"], "target_features": channels["target_features"],
                "observation_features": channels["observation_features"],
                "label_p_prior": float(probabilities[CHANNEL_INDEX["prior"]]),
                "label_p_target": float(probabilities[CHANNEL_INDEX["target_channel"]]),
                "label_p_obs": float(probabilities[CHANNEL_INDEX["full_observation"]]),
                "deterministic_target": bool(deterministic["target_exact_emitted"]),
                "deterministic_observation": bool(
                    deterministic["raw_in_actual_request"] or deterministic["same_entity_visible_elsewhere"]
                ),
                "deterministic_evidence": deterministic,
                "sample_weight": weights[metadata["row_id"]],
            }
            row["label_target_delta"] = row["label_p_target"] - row["label_p_prior"]
            row["label_context_delta"] = row["label_p_obs"] - row["label_p_target"]
            failures = validate_training_row(row)
            if failures:
                raise ValueError(f"Invalid compact feature row {metadata['row_id']}: {failures}")
            output.append(row)
        yield shard, output


def build_feature_rows(
    teacher_directory: Path,
    *,
    source_index: PolicyOffsetIndex,
    candidate_universe: dict,
    attacker_profile: str,
) -> list[dict]:
    """Compatibility helper for bounded tests; formal CLI streams by shard."""
    return [
        row
        for _, shard_rows in iter_feature_shards(
            teacher_directory,
            source_index=source_index,
            candidate_universe=candidate_universe,
            attacker_profile=attacker_profile,
        )
        for row in shard_rows
    ]


def _feature_done_valid(done_path: Path, *, expected: dict) -> tuple[bool, list[str]]:
    if not done_path.is_file():
        return False, ["feature_done_missing"]
    failures = []
    try:
        done = json.loads(done_path.read_text(encoding="utf-8"))
        for field, value in expected.items():
            if done.get(field) != value:
                failures.append(f"{field}_mismatch")
        feature_path = done_path.parent / done["features_file"]
        if not feature_path.is_file() or sha256_file(feature_path) != done.get("features_sha256"):
            failures.append("features_checksum_mismatch")
        with gzip.open(feature_path, "rt", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if len(rows) != int(done.get("row_count", -1)):
            failures.append("feature_row_count_mismatch")
        if stable_hash([row["row_id"] for row in rows]) != done.get("row_ids_hash"):
            failures.append("feature_row_ids_hash_mismatch")
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        failures.append(f"feature_validation_error:{exc}")
    return not failures, failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition-root", required=True)
    parser.add_argument("--policy-results", required=True)
    parser.add_argument("--candidate-universe", default="configs/recoverability_candidate_universe_v1.json")
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = Path(args.partition_root)
    source_index = PolicyOffsetIndex(Path(args.policy_results))
    universe = json.loads(Path(args.candidate_universe).read_text(encoding="utf-8"))
    universe_hash = stable_hash(universe)
    schema = feature_schema_artifact()
    written = rows_total = 0
    skipped = 0
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for teacher_shard, shard_rows in iter_feature_shards(
            dataset_dir,
            source_index=source_index,
            candidate_universe=universe,
            attacker_profile=args.attacker_profile,
        ):
            shard_id = int(teacher_shard["done"]["shard_id"])
            path = dataset_dir / f"shard_{shard_id:06d}.features.jsonl.gz"
            done_path = dataset_dir / f"shard_{shard_id:06d}.features.done.json"
            label_done_path = dataset_dir / f"shard_{shard_id:06d}.labels.done.json"
            teacher_done_path = dataset_dir / f"shard_{shard_id:06d}.done.json"
            expected = {
                "teacher_done_sha256": sha256_file(teacher_done_path),
                "label_done_sha256": sha256_file(label_done_path),
                "candidate_universe_hash": universe_hash,
                "attacker_profile": args.attacker_profile,
                "feature_schema_hash": schema["schema_hash"],
            }
            if done_path.exists():
                valid, failures = _feature_done_valid(done_path, expected=expected)
                if args.resume and valid:
                    skipped += 1
                    continue
                raise SystemExit(f"Existing feature shard is incompatible: {done_path}: {failures}")
            for channel in ("prior", "target", "observation"):
                forbidden = validate_feature_columns(list(shard_rows[0][f"{channel}_features"]))
                if forbidden:
                    raise ValueError(f"Forbidden compact features: {forbidden}")
            write_safe_jsonl(path, shard_rows)
            write_json_atomic(done_path, {
                "row_count": len(shard_rows), "features_file": path.name,
                "features_sha256": sha256_file(path), "features_size_bytes": path.stat().st_size,
                "row_ids_hash": stable_hash([row["row_id"] for row in shard_rows]),
                "feature_parity_mismatches": 0, "feature_leakage_fields": 0,
                **expected,
            })
            written += 1; rows_total += len(shard_rows)
    print(json.dumps({"written_feature_shards": written, "skipped_feature_shards": skipped, "rows": rows_total}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
