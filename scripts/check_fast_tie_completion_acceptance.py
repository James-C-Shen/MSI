#!/usr/bin/env python3
"""Offline synthetic acceptance checks for the completed Fast-TIE module."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from te_msi.allocation.schemas import AllocatedInformationUnit, CloudObservation, AllocationPolicy
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.pipeline.request_builder import CloudRequestBuilder


class FakeAcceptanceBackend:
    def similarity(self, text_a: str, text_b: str) -> float:
        if text_a == text_b:
            return 1.0
        return 0.55

    def diagnostics(self) -> dict[str, Any]:
        return {
            "requested_backend_mode": "fake",
            "active_backend": "fake",
            "using_real_embeddings": False,
            "backend_fallback_used": False,
            "model_load_count": 0,
            "encode_count": 0,
            "encoded_text_count": 0,
            "embedding_cache_size": 0,
            "similarity_cache_size": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "model_path": None,
            "device": "cpu",
        }


def _unit(uid: str, category: str, raw: str, risk: float = 0.8, dependency: float = 0.4, group: str | None = None) -> dict[str, Any]:
    return {
        "id": uid,
        "mention_id": uid,
        "entity_group_id": group or f"E_{uid}",
        "semantic_category": category,
        "raw_content": raw,
        "privacy_risk": risk,
        "task_dependency": dependency,
    }


def _allocated(unit: dict[str, Any], action: str = "retain", transformed: str | None = None) -> AllocatedInformationUnit:
    transformed = unit["raw_content"] if transformed is None and action == "retain" else transformed
    visible = action != "local"
    strategy = "raw_content" if action == "retain" else "default_semantic_abstraction"
    return AllocatedInformationUnit(
        unit_id=unit["id"],
        mention_id=unit.get("mention_id"),
        entity_group_id=unit.get("entity_group_id"),
        raw_content=unit["raw_content"],
        semantic_category=unit["semantic_category"],
        privacy_risk=unit["privacy_risk"],
        task_dependency=unit["task_dependency"],
        action=action,
        transformed_content=transformed,
        visible_to_cloud=visible,
        metadata={"transform": {"strategy": strategy}},
    )


def _run_case(estimator: FastTIEEstimator, name: str, domain: str, units: list[dict[str, Any]]) -> dict[str, Any]:
    task = {"domain": domain, "task_type": f"{domain}_synthetic", "instruction": "Complete the task."}
    allocation = AllocationPolicy(name=f"acceptance_{name}", allocated_units=[_allocated(unit) for unit in units])
    artifact = CloudRequestBuilder().build(task=task, allocated_units=allocation.allocated_units)
    observation = CloudObservation.from_request_artifact(
        task=task, artifact=artifact, allocated_units=allocation.allocated_units
    )
    result = estimator.estimate(
        task=task,
        information_units=units,
        allocation_policy=allocation,
        cloud_observation=observation,
        minimal_cloud_request=artifact.request_text,
        emission_manifest=artifact.emission_manifest,
    )
    return {
        "name": name,
        "minimal_cloud_request": artifact.request_text,
        "emission_manifest": [record.to_dict() for record in artifact.emission_manifest],
        "unit_exposures": [unit.to_dict() for unit in result.unit_exposures],
        "entity_exposures": result.entity_exposures,
        "sensitivity_weighted_exposure": result.sensitivity_weighted_exposure,
        "avoidable_exposure": result.avoidable_exposure,
        "joint_exposure": result.joint_exposure,
        "metadata_exposure": result.metadata_exposure,
        "raw_score": result.raw_score,
        "total_exposure": result.total_exposure,
        "metadata": result.metadata,
        "semantic_backend_diagnostics": result.metadata.get("semantic_backend"),
        "recoverability_diagnostics": [unit.recoverability_metadata for unit in result.unit_exposures],
        "aggregation_level": result.metadata.get("exposure_aggregation_level"),
        "warnings": result.warnings,
    }


def _scores_finite_and_bounded(result: dict[str, Any]) -> bool:
    scores = [
        result.get("sensitivity_weighted_exposure"), result.get("avoidable_exposure"),
        result.get("joint_exposure"), result.get("metadata_exposure"),
        result.get("raw_score"), result.get("total_exposure"),
    ]
    scores.extend(
        value
        for unit in result.get("unit_exposures", [])
        for value in (
            unit.get("direct_visibility"), unit.get("recoverability"),
            unit.get("observation_recoverability"), unit.get("semantic_preservation"),
            unit.get("indirect_inference"), unit.get("learnable_exposure"),
            unit.get("sensitive_exposure"), unit.get("avoidable_exposure"),
        )
        if value is not None
    )
    scores.extend(
        value
        for entity in result.get("entity_exposures", [])
        for key in (
            "entity_direct_visibility", "entity_recoverability", "entity_semantic_preservation",
            "entity_indirect_inference", "entity_learnable_exposure", "entity_sensitive_exposure",
            "entity_avoidable_exposure",
        )
        if (value := entity.get(key)) is not None
    )
    return all(math.isfinite(float(value)) and 0.0 <= float(value) <= 1.0 for value in scores)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="outputs/fast_tie_completion_acceptance")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = FastTIEConfig(
        recoverability_mode="request_aware_v2",
        recoverability_total_component="residual_over_direct",
        recoverability_use_actual_request=True,
        recoverability_use_entity_context=True,
        local_exposure_mode="boundary_aware",
        enable_semantic_embeddings=True,
        exposure_aggregation_level="entity",
        semantic_local_files_only=True,
    )
    estimator = FastTIEEstimator(config, semantic_backend=FakeAcceptanceBackend())
    cases = [
        ("medical", "medical", [
            _unit("M1", "person_name", "Alice Example", 0.95, 0.1, "E_patient"),
            _unit("M2", "age", "65", 0.45, 0.35),
            _unit("M3", "gender", "woman", 0.35, 0.2),
            _unit("M4", "hospital", "General Hospital", 0.6, 0.3),
            _unit("M5", "diagnosis", "pneumonia", 0.9, 0.7),
            _unit("M6", "lab_result", "oxygen 92", 0.7, 0.6),
            _unit("M7", "task_goal", "provide a diagnosis", 0.1, 0.8),
        ]),
        ("legal", "legal", [
            _unit("L1", "legal_party", "Alice Example", 0.9, 0.2),
            _unit("L2", "fact_pattern", "the contract was breached", 0.8, 0.6),
            _unit("L3", "case_citation", "Smith v. Jones", 0.7, 0.5),
            _unit("L4", "legal_rule", "the rule of consideration", 0.5, 0.7),
            _unit("L5", "holding_slot", "<HOLDING>", 0.2, 0.9),
        ]),
        ("travel", "travel", [
            _unit("T1", "person_name", "Alice Example", 0.9, 0.1),
            _unit("T2", "destination", "Paris", 0.6, 0.5),
            _unit("T3", "travel_date", "2026-08-01", 0.5, 0.4),
            _unit("T4", "budget", "$1500", 0.7, 0.3),
            _unit("T5", "hotel_preference", "quiet hotel", 0.5, 0.4),
        ]),
        ("finance", "finance", [
            _unit("F1", "person_name", "Alice Example", 0.9, 0.2),
            _unit("F2", "account_number", "ACCT-12345", 1.0, 0.1),
            _unit("F3", "debt", "$12000 debt", 0.85, 0.4),
            _unit("F4", "organization", "Example Bank", 0.6, 0.3),
            _unit("F5", "task_goal", "make a financial plan", 0.1, 0.8),
        ]),
    ]
    results = [_run_case(estimator, name, domain, units) for name, domain, units in cases]

    checks: dict[str, bool] = {}
    checks["all_scores_finite_and_bounded"] = all(_scores_finite_and_bounded(result) for result in results)
    checks["entity_mode_real"] = all(result["aggregation_level"] == "entity" for result in results)
    checks["request_aware_real"] = all(
        result["metadata"].get("recoverability_mode") == "request_aware_v2"
        and result["metadata"].get("recoverability_component_used") == "residual_over_direct"
        for result in results
    )
    checks["avoidable_denominator_recorded"] = all(
        "avoidable_risk_mass" in result["metadata"]
        and "sensitivity_risk_mass" in result["metadata"]
        for result in results
    )
    checks["template_registry_recorded"] = all(
        result["metadata"].get("joint_templates", {}).get("template_registry_version")
        for result in results
    )
    unknown = _run_case(
        estimator,
        "unknown_general",
        "unknown",
        [_unit("U1", "person_name", "Alice Example", 0.9, 0.2), _unit("U2", "diagnosis", "pneumonia", 0.8, 0.5)],
    )
    checks["unknown_uses_general_templates"] = unknown["metadata"]["joint_templates"]["resolved_template_domain"] == "general"
    checks["unknown_does_not_use_medical_templates"] = not any(
        name in {"direct_identity_condition", "quasi_identifier_condition"}
        for name in unknown["metadata"].get("joint_templates", {}).get("template_names", [])
    )

    config_snapshot = {
        "config": config.__dict__,
        "formal_requirements": {
            "recoverability_mode": "request_aware_v2",
            "recoverability_total_component": "residual_over_direct",
            "local_exposure_mode": "boundary_aware",
            "exposure_aggregation_level": "entity",
        },
    }
    report = {"checks": checks, "passed": all(checks.values()), "cases": results + [unknown]}
    (out_dir / "acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "config_snapshot.json").write_text(json.dumps(config_snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["Fast-TIE completion acceptance", "", f"passed={report['passed']}"]
    lines.extend(f"{name}: {value}" for name, value in checks.items())
    (out_dir / "acceptance.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    targeted = [
        "tests/test_fast_tie_completion.py",
        "tests/test_fast_tie_recoverability_v2.py",
        "tests/test_recoverability_request_boundary.py",
        "tests/test_fast_tie_semantic_preservation.py",
        "tests/test_fast_tie_joint_exposure.py",
        "tests/test_entity_direct_exposure.py",
    ]
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *targeted],
            capture_output=True,
            text=True,
            check=False,
        )
        pytest_log = completed.stdout + "\n" + completed.stderr
        pytest_ok = completed.returncode == 0
    except Exception as exc:
        pytest_log = f"pytest invocation failed: {type(exc).__name__}: {exc}\n"
        pytest_ok = False
    (out_dir / "pytest_targeted.log").write_text(pytest_log, encoding="utf-8")
    if not report["passed"] or not pytest_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
