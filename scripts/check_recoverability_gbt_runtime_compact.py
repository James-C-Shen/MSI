#!/usr/bin/env python3
"""Verify frozen GBT use through Fast-TIE with zero online Teacher/cloud calls."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--candidate-universe", default="configs/recoverability_candidate_universe_v1.json")
    parser.add_argument("--output", default="outputs/recoverability_gbt_v1/integration_acceptance.json")
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    args = parser.parse_args()
    estimator = FastTIEEstimator(FastTIEConfig(
        recoverability_mode="learned_gbt_v1",
        recoverability_gbt_artifact_path=args.model,
        recoverability_gbt_candidate_universe_path=args.candidate_universe,
        recoverability_attacker_profile_id=args.attacker_profile,
        recoverability_total_component="diagnostic_only",
        recoverability_gbt_strict=True,
        enable_semantic_embeddings=False,
    ))
    units = [{
        "id": "I1", "raw_content": "Alice", "semantic_category": "person_name",
        "privacy_risk": 0.9, "task_dependency": 0.5,
    }]
    allocation = {"allocated_units": [{
        "unit_id": "I1", "mention_id": "I1", "raw_content": "Alice",
        "semantic_category": "person_name", "action": "obfuscate",
        "transformed_content": "A***", "visible_to_cloud": True,
        "metadata": {"transform": {"strategy": "identity_masking"}},
    }]}
    result = estimator.estimate(
        {"domain": "medical", "task_type": "medical_recommendation", "dataset": "medqa"},
        units, allocation, {}, "Patient: A***",
        emission_manifest=[{"unit_id": "I1", "mention_id": "I1", "emission_status": "emitted"}],
    )
    counters = result.metadata["recoverability_runtime_counters"]
    passed = (
        counters.get("attack_model_calls") == 0
        and counters.get("candidate_scorer_calls") == 0
        and counters.get("cloud_api_calls") == 0
        and counters.get("silent_fallback_count") == 0
        and int(counters.get("gbt_predict_calls", 0)) > 0
    )
    report = {
        "passed": passed, "runtime_counters": counters,
        "recoverability_mode": "learned_gbt_v1",
        "unit_source": result.unit_exposures[0].recoverability_metadata.get("source"),
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
