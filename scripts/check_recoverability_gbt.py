#!/usr/bin/env python3
"""Strict acceptance checker for a completed Recoverability GBT run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="configs/recoverability_gbt_primary_split_v1.json")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    model_dir, output_dir = Path(args.model_dir), Path(args.output_dir)
    failures = []
    split = _json(Path(args.split))
    for dataset in ("medqa", "casehold", "sharegpt", "wildchat"):
        if int(split.get("per_dataset_counts", {}).get(dataset, {}).get("student_test", 0)) <= 0:
            failures.append(f"student_test_missing_dataset:{dataset}")
    model_paths = list(model_dir.glob("*.joblib"))
    for name in ("metadata.json", "feature_schema.json", "artifact.sha256"):
        if not (model_dir / name).is_file():
            failures.append(f"artifact_file_missing:{name}")
    metadata_path = model_dir / "metadata.json"
    if metadata_path.is_file():
        metadata = _json(metadata_path)
        if metadata.get("status") not in {"formal_candidate_pending_acceptance", "formal_v1"}:
            failures.append(f"artifact_status_not_formal:{metadata.get('status')}")
        if int(metadata.get("candidate_count_policy", 0)) != 16:
            failures.append("candidate_count_policy_not_16")
        teacher_profile = str(metadata.get("teacher_model_profile", "")).lower()
        if not teacher_profile or "fake" in teacher_profile or "smoke" in teacher_profile:
            failures.append("teacher_model_profile_not_formal")
    if len(model_paths) != 1:
        failures.append("exactly_one_joblib_required")
    elif (model_dir / "artifact.sha256").is_file():
        expected = (model_dir / "artifact.sha256").read_text().split()[0]
        actual = hashlib.sha256(model_paths[0].read_bytes()).hexdigest()
        if expected != actual:
            failures.append("artifact_hash_mismatch")
    required_outputs = ["test_metrics.json", "baseline_comparison.json", "integration_acceptance.json", "test_results.txt"]
    for name in required_outputs:
        if not (output_dir / name).is_file():
            failures.append(f"evaluation_file_missing:{name}")
    comparison_path = output_dir / "baseline_comparison.json"
    if comparison_path.is_file() and not _json(comparison_path).get("gbt_beats_global_mean_observation"):
        failures.append("gbt_does_not_beat_global_mean_observation")
    per_dataset_path = output_dir / "per_dataset_metrics.json"
    if not per_dataset_path.is_file():
        failures.append("evaluation_file_missing:per_dataset_metrics.json")
    else:
        per_dataset = _json(per_dataset_path)
        for dataset in ("medqa", "casehold", "sharegpt", "wildchat"):
            value = per_dataset.get(dataset, 0)
            count = value.get("count", value.get("targets", 0)) if isinstance(value, dict) else value
            if int(count or 0) <= 0:
                failures.append(f"student_test_targets_missing:{dataset}")
    integration_path = output_dir / "integration_acceptance.json"
    if integration_path.is_file():
        counters = _json(integration_path).get("runtime_counters", {})
        for name in ("attack_model_calls", "candidate_scorer_calls", "cloud_api_calls", "silent_fallback_count"):
            if counters.get(name) != 0:
                failures.append(f"nonzero_{name}")
        if int(counters.get("gbt_predict_calls", 0)) <= 0:
            failures.append("gbt_predict_calls_not_positive")
    result = {"passed": not failures, "failures": failures, "status": "formal_v1" if not failures else "not_accepted"}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "acceptance.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 1 if args.strict and failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
