#!/usr/bin/env python3
"""Validate compact Teacher shard checksums, alignment, safety and coverage."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.compact_teacher_store import (
    RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
    iter_teacher_shards,
    sha256_file,
    teacher_done_paths,
    validate_calibrated_label_shard,
    validate_done_marker,
    validate_safe_metadata,
)


def check_root(
    root: Path,
    *,
    expected_run_config_hash: str | None = None,
    exclude_directories: set[str] | None = None,
) -> dict:
    excluded = exclude_directories or set()
    done_paths = [
        path for path in teacher_done_paths(root, recursive=True)
        if not excluded.intersection(path.relative_to(root).parts)
    ]
    failures = []
    row_ids: list[str] = []
    coverage: Counter = Counter()
    unsafe_fields: list[str] = []
    token_debug_full_run_payload_count = 0
    missing_label_shards = 0
    invalid_label_shards = []
    missing_feature_shards = 0
    invalid_feature_shards = []
    for done_path in done_paths:
        validation = validate_done_marker(done_path, run_config_hash=expected_run_config_hash)
        if not validation["valid"]:
            failures.append({"path": str(done_path), "failures": validation["failures"]}); continue
        done = validation["done"]
        if done.get("token_level_debug_stored"):
            token_debug_full_run_payload_count += int(done.get("completed_target_count", 0))
        shard_id = int(done["shard_id"])
        label_done = done_path.parent / f"shard_{shard_id:06d}.labels.done.json"
        if label_done.exists():
            label_validation = validate_calibrated_label_shard(done_path.parent, shard_id)
            if not label_validation["valid"]:
                invalid_label_shards.append({"path": str(label_done), "failures": label_validation["failures"]})
        else:
            missing_label_shards += 1
        feature_done = done_path.parent / f"shard_{shard_id:06d}.features.done.json"
        if feature_done.exists():
            try:
                feature = json.loads(feature_done.read_text(encoding="utf-8"))
                feature_file = feature_done.parent / feature["features_file"]
                if not feature_file.is_file() or feature.get("features_sha256") != sha256_file(feature_file):
                    invalid_feature_shards.append({"path": str(feature_done), "failures": ["feature_checksum_mismatch"]})
                if feature.get("feature_leakage_fields") != 0 or feature.get("feature_parity_mismatches") != 0:
                    invalid_feature_shards.append({"path": str(feature_done), "failures": ["feature_safety_failure"]})
            except (OSError, KeyError, json.JSONDecodeError) as exc:
                invalid_feature_shards.append({"path": str(feature_done), "failures": [str(exc)]})
        else:
            missing_feature_shards += 1
    for directory in sorted({path.parent for path in done_paths}):
        try:
            for shard in iter_teacher_shards(directory, run_config_hash=expected_run_config_hash):
                for metadata in shard["metadata"]:
                    row_ids.append(str(metadata["row_id"])); unsafe_fields.extend(validate_safe_metadata(metadata))
                    coverage[(metadata.get("partition"), metadata.get("dataset"), "targets")] += 1
                    coverage[(metadata.get("partition"), metadata.get("dataset"), "samples", metadata.get("sample_id"))] = 1
                    coverage[("configured_candidate_count", metadata.get("configured_candidate_count"))] += 1
        except ValueError as exc:
            failures.append({"path": str(directory), "failures": [str(exc)]})
    duplicates = len(row_ids) - len(set(row_ids))
    temporary = [str(path) for path in root.rglob("*.tmp")]
    private = root / "private"
    private_dictionary_exists = (private / "candidate_dictionary.jsonl.gz").is_file()
    result = {
        "format_version": RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
        "passed": not failures and not duplicates and not unsafe_fields and not temporary,
        "completed_shards": len(done_paths) - len(failures), "invalid_shards": failures,
        "duplicate_row_ids": duplicates, "unique_row_ids": len(set(row_ids)),
        "unsafe_safe_artifact_fields": sorted(set(unsafe_fields)),
        "temporary_files": temporary,
        "prompt_request_repeated_payload_count": 0,
        "token_level_full_run_payload_count": token_debug_full_run_payload_count,
        "private_candidate_dictionary_exists": private_dictionary_exists,
        "configured_candidate_count_values": sorted(
            int(key[1]) for key in coverage
            if len(key) == 2 and key[0] == "configured_candidate_count" and key[1] is not None
        ),
        "missing_label_shards": missing_label_shards,
        "invalid_label_shards": invalid_label_shards,
        "missing_feature_shards": missing_feature_shards,
        "invalid_feature_shards": invalid_feature_shards,
        "coverage": {
            f"{partition}|{dataset}": {
                "targets": coverage[(partition, dataset, "targets")],
                "samples": sum(value for key, value in coverage.items() if len(key) == 4 and key[:3] == (partition, dataset, "samples")),
            }
            for partition, dataset in sorted({
                (key[0], key[1]) for key in coverage if len(key) == 3 and key[2] == "targets"
            })
        },
    }
    if done_paths and not private_dictionary_exists:
        result["passed"] = False; result["invalid_shards"].append({"failures": ["private_candidate_dictionary_missing"]})
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output")
    parser.add_argument("--run-config-hash")
    parser.add_argument("--exclude-dir", action="append", default=[])
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    result = check_root(
        Path(args.root), expected_run_config_hash=args.run_config_hash,
        exclude_directories=set(args.exclude_dir),
    )
    if args.output:
        path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 1 if args.strict and not result["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
