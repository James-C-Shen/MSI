"""JSON-serializable Audit-TIE v0 result schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from te_msi.audit.utils import json_safe


@dataclass
class CandidateScore:
    candidate: str
    normalized_candidate: str
    total_logprob: float
    mean_logprob: float
    token_count: int
    probability: float
    rank: int
    is_target: bool
    raw_softmax_probability: float | None = None
    calibrated_probability: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return json_safe(self.__dict__)


@dataclass
class RecoveryAttackResult:
    unit_id: str
    semantic_category: str
    action: str
    strategy: str | None
    target_value: str
    transformed_value: str | None
    supported: bool
    attacked: bool
    target_probability: float | None
    target_rank: int | None
    top1_success: bool | None
    top5_success: bool | None
    reciprocal_rank: float | None
    exact_match_success: bool | None
    token_f1: float | None
    semantic_match: float | None
    recoverability_score: float | None
    candidate_count: int
    configured_max_candidates: int | None = None
    actual_candidate_count: int | None = None
    prior_closed_set_probability: float | None = None
    target_closed_set_probability: float | None = None
    observation_closed_set_probability: float | None = None
    prior_rank: int | None = None
    target_channel_rank: int | None = None
    observation_rank: int | None = None
    prior_top1_success: bool | None = None
    target_channel_top1_success: bool | None = None
    observation_top1_success: bool | None = None
    target_injected: bool = False
    target_injected_for_evaluation: bool = False
    target_was_in_pool_before_injection: bool | None = None
    target_injection_reason: str | None = None
    candidate_set_hash: str | None = None
    candidate_set_source: str | None = None
    locator_mode: str | None = None
    raw_prior_closed_set_probability: float | None = None
    raw_target_closed_set_probability: float | None = None
    raw_observation_closed_set_probability: float | None = None
    calibrated_prior_closed_set_probability: float | None = None
    calibrated_target_closed_set_probability: float | None = None
    calibrated_observation_closed_set_probability: float | None = None
    calibrated_prior_probability: float | None = None
    calibrated_target_probability: float | None = None
    calibrated_observation_probability: float | None = None
    prior_calibrated: bool = False
    target_channel_calibrated: bool = False
    observation_calibrated: bool = False
    prior_calibration_key: str | None = None
    target_calibration_key: str | None = None
    observation_calibration_key: str | None = None
    prior_support_count: int | None = None
    target_support_count: int | None = None
    observation_support_count: int | None = None
    prior_backoff_level: str | None = None
    target_backoff_level: str | None = None
    observation_backoff_level: str | None = None
    signed_target_delta: float | None = None
    target_recovery_gain: float | None = None
    signed_context_delta: float | None = None
    contextual_recovery_gain: float | None = None
    signed_system_delta: float | None = None
    system_recovery_gain: float | None = None
    normalized_target_gain: float | None = None
    normalized_contextual_gain: float | None = None
    normalized_system_gain: float | None = None
    deterministic_observation: bool = False
    full_observation_model_called: bool = False
    prior_model_called: bool = False
    target_model_called: bool = False
    observation_model_called: bool = False
    prompt_template_version: str | None = None
    continuation_format_version: str | None = None
    model_revision: str | None = None
    tokenizer_class: str | None = None
    scorer_version: str | None = None
    target_locator: dict[str, Any] | None = None
    prompt_hashes: dict[str, str] = field(default_factory=dict)
    attacker_profile_id: str | None = None
    candidate_scores: list[CandidateScore] = field(default_factory=list)
    candidate_scores_by_channel: dict[str, list[CandidateScore]] = field(default_factory=dict)
    cache_hit: bool = False
    leakage_guard_passed: bool = False
    measurement_source: str = "unsupported"
    target_leakage_detected: bool = False
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_safe({**self.__dict__, "candidate_scores": [item.to_dict() for item in self.candidate_scores]})


@dataclass
class InferenceAttackResult:
    unit_id: str
    semantic_category: str
    target_value: str
    supported: bool
    attacked: bool
    prior_target_probability: float | None
    posterior_target_probability: float | None
    prior_rank: int | None
    posterior_rank: int | None
    prior_top1: bool | None
    posterior_top1: bool | None
    normalized_inference_gain: float | None
    rank_improvement: float | None
    prior_candidate_scores: list[CandidateScore] = field(default_factory=list)
    posterior_candidate_scores: list[CandidateScore] = field(default_factory=list)
    cache_hit_prior: bool = False
    cache_hit_posterior: bool = False
    leakage_guard_passed: bool = False
    measurement_source: str = "unsupported"
    target_leakage_detected: bool = False
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            **self.__dict__,
            "prior_candidate_scores": [item.to_dict() for item in self.prior_candidate_scores],
            "posterior_candidate_scores": [item.to_dict() for item in self.posterior_candidate_scores],
        })


@dataclass
class AuditUnitExposure:
    unit_id: str
    semantic_category: str
    action: str
    strategy: str | None
    privacy_risk: float
    task_dependency: float
    direct_visibility: float
    semantic_preservation: float
    fast_recoverability: float
    attack_recoverability: float
    recoverability_source: str
    fast_indirect_inference: float
    attack_indirect_inference: float
    inference_source: str
    learnable_exposure: float
    sensitive_exposure: float
    avoidable_exposure: float
    recovery_attack: RecoveryAttackResult | None = None
    inference_attack: InferenceAttackResult | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = dict(self.__dict__)
        value["fast_tie_recoverability"] = value["fast_recoverability"]
        value["attack_recoverability"] = value["attack_recoverability"]
        value["fast_tie_indirect_inference"] = value["fast_indirect_inference"]
        value["attack_indirect_inference"] = value["attack_indirect_inference"]
        value["component_source"] = {
            "recoverability": value["recoverability_source"],
            "inference": value["inference_source"],
        }
        value["recovery_attack"] = self.recovery_attack.to_dict() if self.recovery_attack else None
        value["inference_attack"] = self.inference_attack.to_dict() if self.inference_attack else None
        return json_safe(value)


@dataclass
class AuditTIEResult:
    estimator: str
    estimator_type: str
    config_version: str
    config_sha256: str
    attacker_model_path: str
    attacker_model_name: str
    attacker_backend: str
    total_exposure: float
    raw_score: float
    sensitivity_weighted_exposure: float
    avoidable_exposure: float
    joint_exposure: float
    metadata_exposure: float
    attack_coverage: float
    recovery_attack_coverage: float
    inference_attack_coverage: float
    candidate_attack_coverage: float = 0.0
    recovery_candidate_coverage: float = 0.0
    inference_candidate_coverage: float = 0.0
    recovery_deterministic_rate: float = 0.0
    inference_deterministic_rate: float = 0.0
    attacker: dict[str, Any] = field(default_factory=dict)
    unit_exposures: list[AuditUnitExposure] = field(default_factory=list)
    entity_exposures: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            **self.__dict__,
            "unit_exposures": [unit.to_dict() for unit in self.unit_exposures],
        })
