"""Audit-TIE aggregation with inference retained as a diagnostic-only attack."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

from te_msi.categories import normalize_information_units, normalize_semantic_category, summarize_category_normalization
from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.attacker_knowledge import AttackerKnowledgeProfile, get_attacker_knowledge_profile
from te_msi.audit.candidate_pools import CandidatePoolBuilder
from te_msi.audit.recoverability_gbt_split import PARTITIONS as GBT_PARTITIONS
from te_msi.audit.config import audit_config_metadata, load_audit_config
from te_msi.audit.inference_attack import run_inference_attack
from te_msi.audit.recovery_attack import run_recovery_attack
from te_msi.audit.schemas import AuditTIEResult, AuditUnitExposure
from te_msi.audit.utils import clamp, normalize_text
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.joint_exposure import estimate_joint_exposure
from te_msi.exposure.metadata_exposure import estimate_metadata_exposure
from te_msi.exposure.direct_visibility import normalize_action
from te_msi.exposure.schemas import UnitExposureFeatures
from te_msi.exposure.versioning import fast_tie_config_from_dict, frozen_fast_tie_metadata, load_fast_tie_config


AUDIT_ESTIMATOR_TYPE = "attack_based_exposure_measurement"
TASK_GOAL_CATEGORIES = {
    "task_goal",
    "prompt_context",
}
TASK_CONTEXT_ROLES = {"task_goal", "task_context"}


def _is_target_slot(unit: dict[str, Any]) -> bool:
    return str(unit.get("role", "")).strip().lower() == "target_slot"


def _is_non_attackable(unit: dict[str, Any]) -> bool:
    """Return whether attack measurements are not meaningful for this IU.

    Task instructions, parser context fragments, and closed-set target slots
    are required for task execution but are not hidden values for the local
    recovery/inference attacker. They still contribute direct visibility when
    visible, so the estimator handles them deterministically below.
    """
    category = normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", "unknown")),
        text=str(unit.get("raw_content", "") or ""),
    )
    role = str(unit.get("role", "")).strip().lower()
    return category in TASK_GOAL_CATEGORIES or role in TASK_CONTEXT_ROLES or _is_target_slot(unit)


def _strategy(unit: dict[str, Any]) -> str | None:
    metadata = unit.get("metadata") or {}
    transform = metadata.get("transform") or metadata
    return transform.get("strategy") if isinstance(transform, dict) else None


def _fast_unit_map(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(unit.get("unit_id", unit.get("id", ""))): unit
        for unit in ((row.get("fast_tie") or {}).get("unit_exposures") or [])
    }


def _target_units(row: dict[str, Any]) -> list[dict[str, Any]]:
    task = (row.get("cloud_observation") or {}).get("task") or row.get("task") or {}
    units = [dict(unit) for unit in ((row.get("allocation_policy") or {}).get("allocated_units") or [])]
    return normalize_information_units(
        units,
        domain=task.get("domain"),
        task_type=task.get("task_type"),
        copy_units=False,
    )


def _audit_fast_config() -> FastTIEConfig:
    return fast_tie_config_from_dict(load_fast_tie_config())


class AuditTIEEstimator:
    def __init__(
        self,
        attacker_model_path: str,
        candidate_pool: dict[str, Any],
        scorer: Any | None,
        cache: AttackCache | None,
        config: dict[str, Any] | None = None,
        mode: str | None = None,
        posterior_source: str | None = None,
        include_candidate_scores: bool = True,
        attack_types: set[str] | None = None,
        minimum_attack_coverage: float | None = None,
        attacker_profile: AttackerKnowledgeProfile | str | None = None,
        split: str = "heldout",
        max_candidates: int | None = None,
        recovery_calibration: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or load_audit_config()
        self.audit_metadata = audit_config_metadata(self.config)
        self.fast_tie_metadata = frozen_fast_tie_metadata(load_fast_tie_config())
        self.attacker_model_path = attacker_model_path
        self.attacker_model_name = Path(attacker_model_path).name
        self.candidate_pool = candidate_pool
        self.scorer = scorer
        self.cache = cache
        self.mode = mode or str(self.config["fallback"]["mode"])
        self.posterior_source = posterior_source or str(self.config["attacker"]["posterior_source"])
        self.include_candidate_scores = include_candidate_scores
        self.attack_types = attack_types or {"recovery", "inference"}
        self.minimum_attack_coverage = (
            float(minimum_attack_coverage)
            if minimum_attack_coverage is not None
            else float(self.config["fallback"]["minimum_attack_coverage"])
        )
        if isinstance(attacker_profile, AttackerKnowledgeProfile):
            profile = attacker_profile
        else:
            profile = get_attacker_knowledge_profile(attacker_profile)
        self.max_candidates = int(max_candidates or profile.max_candidates)
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        self.attacker_profile = replace(profile, max_candidates=self.max_candidates)
        allowed_splits = {"calibration", "heldout", *GBT_PARTITIONS}
        if split not in allowed_splits:
            raise ValueError(f"split must be one of {sorted(allowed_splits)}")
        self.split = split
        self.recovery_calibration = recovery_calibration
        if self.mode not in {"strict", "hybrid"}:
            raise ValueError("Audit-TIE mode must be strict or hybrid")

    def _candidates(self, row: dict[str, Any], unit: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
        category = normalize_semantic_category(
            unit.get("semantic_category", "unknown"),
            text=str(unit.get("raw_content", "") or ""),
        )
        if _is_non_attackable(unit):
            return [], {}
        options = ((row.get("gold") or {}).get("options") or [])
        category_key = category
        pool_key = category_key
        pool_values = list(self.candidate_pool.get("categories", {}).get(pool_key, []))
        if category_key not in {"age", "gender", "symptom", "person_name", "diagnosis", "suspected_diagnosis"} and len(pool_values) < 3:
            return [], {}
        candidates, pool_metadata = CandidatePoolBuilder(
            seed=int(self.candidate_pool.get("metadata", {}).get("seed", 42))
        ).candidates_for_with_metadata(
            self.candidate_pool,
            category,
            str(unit.get("raw_content") or ""),
            options=(
                options
                if self.attacker_profile.knows_answer_options
                and category in {"diagnosis", "suspected_diagnosis"}
                else None
            ),
            max_candidates=self.max_candidates,
        )
        if category_key in {"age", "gender", "symptom", "person_name", "diagnosis", "suspected_diagnosis"} or len(candidates) >= 3:
            return candidates, pool_metadata
        return [], pool_metadata

    def estimate(self, row: dict[str, Any]) -> AuditTIEResult:
        fast_units = _fast_unit_map(row)
        target_units = _target_units(row)
        category_summary = summarize_category_normalization(target_units)
        aggregation = self.config["aggregation"]
        unit_exposures: list[AuditUnitExposure] = []
        warnings: list[str] = []
        recovery_eligible = recovery_attacked = 0
        inference_eligible = inference_attacked = 0
        recovery_candidate_attacked = recovery_deterministic = 0
        inference_candidate_attacked = inference_deterministic = 0
        for unit in target_units:
            unit_id = str(unit.get("unit_id", unit.get("id", "")))
            category = normalize_semantic_category(
                unit.get("semantic_category", "unknown"),
                text=str(unit.get("raw_content", "") or ""),
            )
            non_attackable = _is_non_attackable(unit)
            action = normalize_action(unit.get("action", "local"))
            fast = fast_units.get(unit_id, {})
            fast_recovery = clamp(fast.get("recoverability", 0.0))
            fast_inference = clamp(fast.get("indirect_inference", 0.0))
            candidates, candidate_pool_metadata = self._candidates(row, unit)
            recovery_result = None
            inference_result = None
            if "recovery" in self.attack_types and not non_attackable:
                recovery_eligible += 1
                recovery_result = run_recovery_attack(
                    row, unit, candidates, self.scorer, self.cache,
                    strict_guard=bool(self.config["attacker"]["strict_target_leakage_guard"]),
                    attacker_profile=self.attacker_profile,
                    calibration=self.recovery_calibration,
                    configured_max_candidates=self.max_candidates,
                    candidate_pool_metadata=candidate_pool_metadata,
                )
                if recovery_result.attacked:
                    recovery_attacked += 1
                if recovery_result.measurement_source.startswith("candidate_logprob"):
                    recovery_candidate_attacked += 1
                elif recovery_result.measurement_source.startswith("deterministic"):
                    recovery_deterministic += 1
            if "inference" in self.attack_types and not non_attackable:
                inference_eligible += 1
                inference_result = run_inference_attack(
                    row, unit, candidates, self.scorer, self.cache,
                    posterior_source=self.posterior_source,
                    strict_guard=bool(self.config["attacker"]["strict_target_leakage_guard"]),
                )
                if inference_result.attacked:
                    inference_attacked += 1
                if inference_result.measurement_source == "candidate_logprob":
                    inference_candidate_attacked += 1
                elif inference_result.measurement_source == "deterministic":
                    inference_deterministic += 1
            direct = clamp(fast.get("direct_visibility", 0.0))
            semantic = clamp(fast.get("semantic_preservation", 0.0))
            privacy = clamp(unit.get("privacy_risk", 0.0))
            dependency = clamp(unit.get("task_dependency", unit.get("dependency", 0.0)))
            if non_attackable:
                # These units are not valid hidden-value attack targets. Their
                # exposure is represented by direct visibility only, while
                # attack components are explicitly marked not applicable.
                attack_recovery = 0.0
                recovery_source = "not_applicable"
                attack_inference = 0.0
                inference_source = "not_applicable"
                learnable = direct
            elif recovery_result and recovery_result.recoverability_score is not None:
                attack_recovery = clamp(recovery_result.recoverability_score)
                recovery_source = "attack_measurement"
            elif self.mode == "hybrid":
                attack_recovery = clamp(fast.get("observation_recoverability", fast_recovery))
                recovery_source = "fast_tie_request_aware_fallback"
            else:
                attack_recovery = None
                recovery_source = "unsupported"
            if non_attackable:
                attack_inference = 0.0
                inference_source = "not_applicable"
            elif inference_result and inference_result.normalized_inference_gain is not None:
                attack_inference = clamp(inference_result.normalized_inference_gain)
                inference_source = "attack_measurement"
            elif self.mode == "hybrid":
                attack_inference = fast_inference
                inference_source = "fast_tie_prior_fallback"
            else:
                attack_inference = None
                inference_source = "unsupported"
            if not non_attackable and action == "local":
                learnable = None if attack_recovery is None else clamp(max(direct, attack_recovery))
            elif not non_attackable and attack_recovery is None:
                learnable = None
            elif not non_attackable:
                weighted = (
                    aggregation["alpha_visibility"] * direct
                    + aggregation["alpha_recoverability"] * attack_recovery
                    + aggregation["alpha_semantic"] * semantic
                )
                learnable = clamp(max(direct, weighted))
            if learnable is not None:
                sensitive = clamp(privacy * learnable)
                avoidable = clamp(privacy * (1.0 - dependency) * learnable)
            else:
                sensitive = avoidable = None
            if learnable is None:
                warnings.append(f"unsupported_audit_components:{unit_id}")
            unit_exposures.append(
                AuditUnitExposure(
                    unit_id=unit_id,
                    semantic_category=category,
                    action=action,
                    strategy=_strategy(unit),
                    privacy_risk=privacy,
                    task_dependency=dependency,
                    direct_visibility=direct,
                    semantic_preservation=semantic,
                    fast_recoverability=fast_recovery,
                    attack_recoverability=attack_recovery,
                    recoverability_source=recovery_source,
                    fast_indirect_inference=fast_inference,
                    attack_indirect_inference=attack_inference,
                    inference_source=inference_source,
                    learnable_exposure=learnable,
                    sensitive_exposure=sensitive,
                    avoidable_exposure=avoidable,
                    recovery_attack=recovery_result,
                    inference_attack=inference_result,
                    metadata={
                        "candidate_count": len(candidates),
                        "configured_max_candidates": self.max_candidates,
                        "actual_candidate_count": len(candidates),
                        "target_injected_for_evaluation": candidate_pool_metadata.get("target_injected_for_evaluation"),
                        "target_was_in_pool_before_injection": candidate_pool_metadata.get("target_was_in_pool_before_injection"),
                        "attacker_profile_id": self.attacker_profile.profile_id,
                        "resolved_split": self.split,
                        "knows_answer_options": self.attacker_profile.knows_answer_options,
                        "heldout_options_added": bool(
                            self.attacker_profile.knows_answer_options
                            and {
                                normalize_text(value) for value in ((row.get("gold") or {}).get("options") or [])
                            } & {normalize_text(value) for value in candidates}
                        ),
                        "option_candidate_count": len(
                            {
                                normalize_text(value) for value in ((row.get("gold") or {}).get("options") or [])
                            } & {normalize_text(value) for value in candidates}
                        ) if self.attacker_profile.knows_answer_options else 0,
                        "local_boundary_override_applied": bool(
                            action == "local" and learnable is not None and learnable > (attack_inference or 0.0)
                        ),
                    },
                )
            )
        recovered_coverage = recovery_attacked / recovery_eligible if recovery_eligible else 1.0
        inference_coverage = inference_attacked / inference_eligible if inference_eligible else 1.0
        recovery_candidate_coverage = recovery_candidate_attacked / recovery_eligible if recovery_eligible else 1.0
        inference_candidate_coverage = inference_candidate_attacked / inference_eligible if inference_eligible else 1.0
        candidate_denominator = recovery_eligible + inference_eligible
        candidate_coverage = (
            (recovery_candidate_attacked + inference_candidate_attacked) / candidate_denominator
            if candidate_denominator else 1.0
        )
        recovery_deterministic_rate = recovery_deterministic / recovery_eligible if recovery_eligible else 0.0
        inference_deterministic_rate = inference_deterministic / inference_eligible if inference_eligible else 0.0
        component_denominator = recovery_eligible + inference_eligible
        component_coverage = (recovery_attacked + inference_attacked) / component_denominator if component_denominator else 1.0
        if self.mode == "strict" and component_coverage < self.minimum_attack_coverage:
            warnings.append("minimum_attack_coverage_not_met")
        missing = [unit for unit in unit_exposures if unit.learnable_exposure is None]
        attacker_diagnostics = self.scorer.diagnostics() if self.scorer is not None else {"model_load_count": 0}
        attacker_info = {
            "model_path": self.attacker_model_path,
            "model_name": self.attacker_model_name,
            "backend": "CandidateLogProbScorer",
            **attacker_diagnostics,
            "cache": self.cache.diagnostics() if self.cache is not None else None,
            "cloud_model_called": False,
            "gpt4o_called": False,
            "attacker_profile": self.attacker_profile.to_dict(),
            "resolved_split": self.split,
            "resolved_candidate_count": self.max_candidates,
        }
        if missing and self.mode == "strict":
            return AuditTIEResult(
                estimator="audit_tie_v0", estimator_type=AUDIT_ESTIMATOR_TYPE,
                config_version=self.config["config_version"], config_sha256=self.audit_metadata["audit_tie_config_sha256"],
                attacker_model_path=self.attacker_model_path, attacker_model_name=self.attacker_model_name,
                attacker_backend="CandidateLogProbScorer", total_exposure=None, raw_score=None,
                sensitivity_weighted_exposure=None, avoidable_exposure=None, joint_exposure=None,
                metadata_exposure=None, attack_coverage=component_coverage,
                recovery_attack_coverage=recovered_coverage, inference_attack_coverage=inference_coverage,
                candidate_attack_coverage=candidate_coverage,
                recovery_candidate_coverage=recovery_candidate_coverage,
                inference_candidate_coverage=inference_candidate_coverage,
                recovery_deterministic_rate=recovery_deterministic_rate,
                inference_deterministic_rate=inference_deterministic_rate,
                unit_exposures=unit_exposures, attacker=attacker_info,
                warnings=list(dict.fromkeys(warnings)),
                metadata={**self.audit_metadata, **self.fast_tie_metadata, "mode": self.mode, "attack_types": sorted(self.attack_types),
                          "minimum_attack_coverage": self.minimum_attack_coverage, "attacker": attacker_info,
                          "indirect_inference_role": "diagnostic_only",
                          "main_tie_components": ["direct_visibility", "recoverability", "semantic_preservation"],
                          "category_normalization_summary": category_summary,
                          "resolved_attacker_profile": self.attacker_profile.profile_id,
                          "resolved_split": self.split,
                          "resolved_candidate_count": self.max_candidates,
                          "complete": False},
            )
        usable = [unit for unit in unit_exposures if unit.learnable_exposure is not None]
        risk_mass = sum(unit.privacy_risk for unit in usable)
        denominator = max(risk_mass, 1e-8)
        sensitivity = clamp(sum(unit.sensitive_exposure or 0.0 for unit in usable) / denominator)
        avoidable = clamp(sum(unit.avoidable_exposure or 0.0 for unit in usable) / denominator)
        fast_config = _audit_fast_config()
        joint_inputs = [
            UnitExposureFeatures(
                unit_id=unit.unit_id, semantic_category=unit.semantic_category, action=unit.action,
                privacy_risk=unit.privacy_risk, task_dependency=unit.task_dependency,
                raw_content=None, transformed_content=None, visible_to_cloud=unit.action != "local",
                direct_visibility=unit.direct_visibility, recoverability=clamp(unit.attack_recoverability or 0.0),
                semantic_preservation=unit.semantic_preservation,
                indirect_inference=clamp(unit.attack_indirect_inference or 0.0),
                learnable_exposure=clamp(unit.learnable_exposure or 0.0),
                sensitive_exposure=clamp(unit.sensitive_exposure or 0.0),
                avoidable_exposure=clamp(unit.avoidable_exposure or 0.0), metadata={},
            )
            for unit in usable
        ]
        task = (row.get("cloud_observation") or {}).get("task") or {}
        domain = str(task.get("domain") or task.get("task_type") or "medical")
        joint, joint_records = estimate_joint_exposure(joint_inputs, domain)
        metadata_exposure, metadata_details = estimate_metadata_exposure(
            task=task,
            cloud_observation=row.get("cloud_observation") or {},
            minimal_cloud_request=str(row.get("minimal_cloud_request") or ""),
            num_total_units=len(unit_exposures),
            config=fast_config,
        )
        raw_score = clamp(
            aggregation["lambda_sensitive"] * sensitivity
            + aggregation["lambda_avoidable"] * avoidable
            + aggregation["lambda_joint"] * joint
            + aggregation["lambda_metadata"] * metadata_exposure
        )
        normalizer = 1.0 - math.exp(-aggregation["kappa"])
        total = clamp((1.0 - math.exp(-aggregation["kappa"] * raw_score)) / normalizer)
        return AuditTIEResult(
            estimator="audit_tie_v0", estimator_type=AUDIT_ESTIMATOR_TYPE,
            config_version=self.config["config_version"], config_sha256=self.audit_metadata["audit_tie_config_sha256"],
            attacker_model_path=self.attacker_model_path, attacker_model_name=self.attacker_model_name,
            attacker_backend="CandidateLogProbScorer", total_exposure=total, raw_score=raw_score,
            sensitivity_weighted_exposure=sensitivity, avoidable_exposure=avoidable,
            joint_exposure=clamp(joint), metadata_exposure=clamp(metadata_exposure),
            attack_coverage=component_coverage, recovery_attack_coverage=recovered_coverage,
            inference_attack_coverage=inference_coverage, unit_exposures=unit_exposures, attacker=attacker_info,
            candidate_attack_coverage=candidate_coverage,
            recovery_candidate_coverage=recovery_candidate_coverage,
            inference_candidate_coverage=inference_candidate_coverage,
            recovery_deterministic_rate=recovery_deterministic_rate,
            inference_deterministic_rate=inference_deterministic_rate,
            warnings=list(dict.fromkeys(warnings)), metadata={
                **self.audit_metadata, **self.fast_tie_metadata, "mode": self.mode, "attack_types": sorted(self.attack_types),
                "minimum_attack_coverage": self.minimum_attack_coverage,
                "indirect_inference_role": "diagnostic_only",
                "main_tie_components": ["direct_visibility", "recoverability", "semantic_preservation"],
                "posterior_source": self.posterior_source,
                "risk_mass": risk_mass, "joint_exposures": [record.to_dict() for record in joint_records],
                "metadata_exposure_details": metadata_details, "attacker": attacker_info,
                "candidate_pool_metadata": self.candidate_pool.get("metadata", {}),
                "resolved_attacker_profile": self.attacker_profile.profile_id,
                "resolved_split": self.split,
                "resolved_candidate_count": self.max_candidates,
                "category_normalization_summary": category_summary,
                "complete": not bool(missing),
            },
        )
