#!/usr/bin/env python3
"""Strict acceptance checks for three-channel Recoverability audit output."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.recovery_split import validate_sample_entity_split
from te_msi.audit.recoverability_gbt_split import validate_primary_split


CHANNELS = ("prior", "target_channel", "full_observation")
RAW_FIELDS = (
    "raw_prior_closed_set_probability",
    "raw_target_closed_set_probability",
    "raw_observation_closed_set_probability",
)
CAL_FIELDS = (
    "calibrated_prior_closed_set_probability",
    "calibrated_target_closed_set_probability",
    "calibrated_observation_closed_set_probability",
)


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check(results: list[dict], split_artifact: dict | None = None) -> dict:
    failures: list[dict] = []
    counts = {"targets": 0, "candidate_hash_mismatch": 0, "prompt_guard_failure": 0, "probability_failure": 0}
    for row in results:
        audit = row.get("audit_tie") or {}
        for unit in audit.get("unit_exposures") or []:
            attack = unit.get("recovery_attack") or {}
            if not attack:
                continue
            counts["targets"] += 1
            identity = f"{row.get('sample_id')}:{row.get('policy_name')}:{unit.get('unit_id')}"
            metadata = attack.get("metadata") or {}
            hashes = metadata.get("candidate_set_hashes") or {}
            present_hashes = {hashes.get(channel) for channel in CHANNELS if hashes.get(channel)}
            if len(present_hashes) > 1 or (metadata.get("candidate_set_hash_consistent") is False):
                counts["candidate_hash_mismatch"] += 1
                failures.append({"id": identity, "reason": "candidate_set_hash_mismatch", "hashes": hashes})
            if attack.get("actual_candidate_count") is not None and attack.get("candidate_count") != attack.get("actual_candidate_count"):
                failures.append({"id": identity, "reason": "actual_candidate_count_mismatch"})
            guards = metadata.get("prompt_guards") or {}
            if any(not bool(value.get("passed")) for value in guards.values()):
                counts["prompt_guard_failure"] += 1
                failures.append({"id": identity, "reason": "prompt_guard_failure"})
            for name in RAW_FIELDS + CAL_FIELDS:
                value = attack.get(name)
                if value is not None and (not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0):
                    counts["probability_failure"] += 1
                    failures.append({"id": identity, "reason": "probability_out_of_range", "field": name})
            calibrated_flags = (
                bool(attack.get("prior_calibrated")),
                bool(attack.get("target_channel_calibrated")),
                bool(attack.get("observation_calibrated")),
            )
            for flag, field in zip(calibrated_flags, CAL_FIELDS):
                if not flag and attack.get(field) is not None:
                    failures.append({"id": identity, "reason": "uncalibrated_field_populated", "field": field})
                if flag and attack.get(field) is None:
                    failures.append({"id": identity, "reason": "calibrated_field_missing", "field": field})
            if attack.get("deterministic_observation"):
                if attack.get("raw_observation_closed_set_probability") != 1.0:
                    failures.append({"id": identity, "reason": "deterministic_observation_not_one"})
                if not attack.get("prior_model_called") and not attack.get("target_model_called"):
                    failures.append({"id": identity, "reason": "deterministic_prior_target_attacks_missing"})
            for channel, scores in (metadata.get("variant_candidate_scores") or {}).items():
                if channel not in CHANNELS or not scores:
                    continue
                probabilities = [float(score.get("raw_softmax_probability", score.get("probability", 0.0))) for score in scores]
                if abs(sum(probabilities) - 1.0) > 1e-5:
                    failures.append({"id": identity, "reason": "candidate_probabilities_do_not_sum_to_one", "channel": channel})
                target_scores = [score for score in scores if score.get("is_target")]
                if not target_scores:
                    failures.append({"id": identity, "reason": "target_missing_from_candidate_set", "channel": channel})
                calibrated_scores = [score.get("calibrated_probability") for score in scores]
                if any(value is not None for value in calibrated_scores):
                    order_raw = [score.get("candidate") for score in sorted(scores, key=lambda item: item.get("raw_softmax_probability", item.get("probability", 0.0)), reverse=True)]
                    order_cal = [score.get("candidate") for score in sorted(scores, key=lambda item: item.get("calibrated_probability", -1.0), reverse=True)]
                    if order_raw != order_cal:
                        failures.append({"id": identity, "reason": "calibration_changed_rank", "channel": channel})
    split_result = (
        validate_primary_split(split_artifact)
        if split_artifact and split_artifact.get("version") == "recoverability_gbt_primary_split_v1"
        else validate_sample_entity_split(split_artifact)
        if split_artifact else {"valid": True, "failures": []}
    )
    if not split_result["valid"]:
        failures.append({"reason": "split_leakage", "details": split_result["failures"]})
    return {"passed": not failures, "counts": counts, "failures": failures, "split_validation": split_result}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    split = json.loads(Path(args.split).read_text(encoding="utf-8")) if args.split else None
    result = check(_rows(Path(args.input)), split)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
