#!/usr/bin/env python3
"""Fit and apply independent three-channel Recoverability temperatures."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.recovery_calibration import (
    apply_recovery_temperature_calibration,
    calibrate_recovery_channels,
)
from te_msi.audit.utils import stable_hash
from te_msi.audit.recoverability_gbt_split import infer_dataset


def _rows(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _variant_rows(rows: list[dict]) -> list[dict]:
    """Expand raw nested audit output without writing target raw values."""
    expanded: list[dict] = []
    for row in rows:
        audit = row.get("audit_tie")
        if not isinstance(audit, dict):
            if row.get("variant") and row.get("logits"):
                expanded.append(dict(row))
            continue
        for unit in audit.get("unit_exposures") or []:
            attack = unit.get("recovery_attack") or {}
            metadata = attack.get("metadata") or {}
            candidate_hashes = metadata.get("candidate_set_hashes") or {}
            for variant, scores in (metadata.get("variant_candidate_scores") or {}).items():
                if not scores:
                    continue
                target_index = next((index for index, score in enumerate(scores) if score.get("is_target")), -1)
                if target_index < 0:
                    continue
                expanded.append({
                    "sample_id": row.get("sample_id"),
                    "dataset": row.get("dataset") or infer_dataset(row),
                    "partition": row.get("partition"),
                    "policy_name": row.get("policy_name"),
                    "unit_id": unit.get("unit_id"),
                    "variant": variant,
                    "semantic_category": unit.get("semantic_category", "unknown"),
                    "strategy": unit.get("strategy"),
                    "action": unit.get("action"),
                    "emission_status": (metadata.get("prompt_guards", {}).get(variant) or {}).get("emission_status", "unavailable"),
                    "candidate_count": len(scores),
                    "candidate_set_hash": candidate_hashes.get(variant),
                    "logits": [score.get("mean_logprob", score.get("total_logprob", -1e9)) for score in scores],
                    "mean_logprobs": [score.get("mean_logprob", score.get("total_logprob", -1e9)) for score in scores],
                    "target_index": target_index,
                    "top1_success": bool(scores[target_index].get("rank") == 1),
                    "top5_success": bool(scores[target_index].get("rank", 10**9) <= 5),
                })
    return expanded


def _validate_protocol(rows: list[dict]) -> None:
    grouped: dict[tuple[str, str, str], dict[str, str | None]] = defaultdict(dict)
    for row in rows:
        key = (str(row.get("sample_id")), str(row.get("policy_name")), str(row.get("unit_id")))
        grouped[key][str(row.get("variant"))] = row.get("candidate_set_hash")
    failures = []
    for key, values in grouped.items():
        hashes = {value for value in values.values() if value}
        if len(hashes) > 1:
            failures.append({"target": key, "candidate_set_hashes": values})
    if failures:
        raise ValueError(f"Three-channel candidate-set identity failed for {len(failures)} targets")


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _apply_to_rows(rows: list[dict], artifact: dict) -> list[dict]:
    output = []
    for row in rows:
        value = json.loads(json.dumps(row, ensure_ascii=False))
        audit = value.get("audit_tie")
        if isinstance(audit, dict):
            for unit in audit.get("unit_exposures") or []:
                attack = unit.get("recovery_attack")
                if not isinstance(attack, dict):
                    continue
                applied = apply_recovery_temperature_calibration(
                    attack, artifact, dataset=value.get("dataset") or infer_dataset(value)
                )
                mapping = {
                    "prior": "prior",
                    "target_channel": "target",
                    "full_observation": "observation",
                }
                for variant, channel in mapping.items():
                    result = applied.get(variant)
                    if not result:
                        continue
                    score_rows = (attack.get("metadata") or {}).get("variant_candidate_scores", {}).get(variant, [])
                    for index, score in enumerate(score_rows):
                        raw_vector = result.get("raw_vector") or []
                        calibrated_vector = result.get("calibrated_vector") or []
                        if index < len(raw_vector):
                            score["raw_softmax_probability"] = raw_vector[index]
                        score["calibrated_probability"] = calibrated_vector[index] if index < len(calibrated_vector) else None
                    attack[f"raw_{channel}_closed_set_probability"] = result.get("raw_probability")
                    attack[f"calibrated_{channel}_closed_set_probability"] = result.get("calibrated_probability") if result.get("calibrated") else None
                    compatibility_channel = "target_channel" if channel == "target" else channel
                    attack[f"{compatibility_channel}_calibrated"] = bool(result.get("calibrated"))
                    attack[f"{compatibility_channel}_calibration_key"] = result.get("calibration_key")
                    attack[f"{compatibility_channel}_support_count"] = result.get("calibration_support")
                    attack[f"{compatibility_channel}_backoff_level"] = result.get("calibration_backoff")
                attack["calibrated_prior_probability"] = attack.get("calibrated_prior_closed_set_probability")
                attack["calibrated_target_probability"] = attack.get("calibrated_target_closed_set_probability")
                attack["calibrated_observation_probability"] = attack.get("calibrated_observation_closed_set_probability")
                calibrated_obs = attack.get("calibrated_observation_closed_set_probability")
                raw_obs = attack.get("raw_observation_closed_set_probability")
                attack["recoverability_score"] = calibrated_obs if calibrated_obs is not None else raw_obs
                attack["target_probability"] = attack["recoverability_score"]
        output.append(value)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit/apply three-channel Recoverability temperature calibration")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--output", default="configs/recoverability_three_channel_temperature_v1.json")
    parser.add_argument("--calibrated-heldout-output")
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--locator-mode", default="request_only")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--min-support", type=int, default=20)
    args = parser.parse_args()
    calibration_source, heldout_source = _rows(args.calibration), _rows(args.heldout)
    calibration_rows, heldout_rows = _variant_rows(calibration_source), _variant_rows(heldout_source)
    if not calibration_rows or not heldout_rows:
        raise SystemExit("Calibration and held-out inputs must contain scoreable three-channel results")
    _validate_protocol(calibration_rows)
    _validate_protocol(heldout_rows)
    artifact = calibrate_recovery_channels(
        calibration_rows, heldout_rows,
        attacker_profile_id=args.attacker_profile,
        model_revision=args.model_revision,
        dataset_hash=stable_hash({"calibration": len(calibration_source), "heldout": len(heldout_source)}),
        split_hash=stable_hash({"calibration": [row.get("sample_id") for row in calibration_rows], "heldout": [row.get("sample_id") for row in heldout_rows]}),
        min_support=args.min_support,
    )
    artifact.update({
        "locator_mode": args.locator_mode,
        "candidate_count_policy": "actual_candidate_count_recorded_per_target",
        "continuation_format_version": "leading_space_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    output = Path(args.output)
    _write(output, artifact)
    metrics = {"calibration": artifact.get("calibration_metrics"), "heldout": artifact.get("heldout_metrics"), "artifact": str(output)}
    _write(output.parent / "calibration_metrics.json", metrics)
    heldout_metrics = artifact.get("heldout_metrics") or {}
    for channel, filename in (("prior", "prior_reliability.json"), ("target", "target_reliability.json"), ("observation", "observation_reliability.json")):
        _write(output.parent / filename, (heldout_metrics.get(channel) or {}).get("reliability_bins", []))
    if args.calibrated_heldout_output:
        calibrated = _apply_to_rows(heldout_source, artifact)
        destination = Path(args.calibrated_heldout_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in calibrated), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
