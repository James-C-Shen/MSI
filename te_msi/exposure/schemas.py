"""Serializable Fast-TIE result schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class UnitExposureFeatures:
    unit_id: str
    semantic_category: str
    action: str
    privacy_risk: float
    task_dependency: float
    raw_content: str | None
    transformed_content: str | None
    visible_to_cloud: bool
    direct_visibility: float
    recoverability: float
    semantic_preservation: float
    indirect_inference: float
    learnable_exposure: float
    sensitive_exposure: float
    avoidable_exposure: float
    recoverability_legacy_proxy: float | None = None
    prior_recoverability: float | None = None
    prior_recoverability_proxy: float | None = None
    target_channel_recoverability: float | None = None
    observation_recoverability: float | None = None
    contextual_recovery_gain: float | None = None
    normalized_contextual_gain: float | None = None
    recovery_gain_over_prior: float | None = None
    signed_prior_delta: float | None = None
    absolute_residual_over_direct: float | None = None
    normalized_residual_over_direct: float | None = None
    residual_over_direct: float | None = None
    recoverability_metadata: dict[str, Any] = field(default_factory=dict)
    nominal_action: str | None = None
    local_exposure_mode: str | None = None
    local_boundary_override_applied: bool = False
    local_direct_visibility: float | None = None
    local_recoverability: float | None = None
    local_final_learnable_exposure: float | None = None
    mention_id: str | None = None
    entity_group_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # These fields are appended to preserve positional compatibility with the
    # historical UnitExposureFeatures constructor.
    recoverability_component_used: str | None = None
    recoverability_fallback_used: bool = False
    recoverability_fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "mention_id": self.mention_id or self.unit_id,
            "entity_group_id": self.entity_group_id or self.unit_id,
            "semantic_category": self.semantic_category,
            "action": self.action,
            "privacy_risk": float(self.privacy_risk),
            "task_dependency": float(self.task_dependency),
            "raw_content": self.raw_content,
            "transformed_content": self.transformed_content,
            "visible_to_cloud": bool(self.visible_to_cloud),
            "direct_visibility": float(self.direct_visibility),
            "recoverability": float(self.recoverability),
            "recoverability_component_used": self.recoverability_component_used,
            "recoverability_legacy_proxy": self.recoverability_legacy_proxy,
            "prior_recoverability": self.prior_recoverability,
            "prior_recoverability_proxy": self.prior_recoverability_proxy,
            "target_channel_recoverability": self.target_channel_recoverability,
            "observation_recoverability": self.observation_recoverability,
            "contextual_recovery_gain": self.contextual_recovery_gain,
            "normalized_contextual_gain": self.normalized_contextual_gain,
            "recovery_gain_over_prior": self.recovery_gain_over_prior,
            "signed_prior_delta": self.signed_prior_delta,
            "absolute_residual_over_direct": self.absolute_residual_over_direct,
            "normalized_residual_over_direct": self.normalized_residual_over_direct,
            "residual_over_direct": self.residual_over_direct,
            "recoverability_metadata": dict(self.recoverability_metadata),
            "recoverability_fallback_used": bool(self.recoverability_fallback_used),
            "recoverability_fallback_reason": self.recoverability_fallback_reason,
            "nominal_action": self.nominal_action or self.action,
            "local_exposure_mode": self.local_exposure_mode,
            "local_boundary_override_applied": bool(self.local_boundary_override_applied),
            "local_direct_visibility": self.local_direct_visibility,
            "local_recoverability": self.local_recoverability,
            "local_final_learnable_exposure": self.local_final_learnable_exposure,
            "semantic_preservation": float(self.semantic_preservation),
            "indirect_inference": float(self.indirect_inference),
            "learnable_exposure": float(self.learnable_exposure),
            "sensitive_exposure": float(self.sensitive_exposure),
            "avoidable_exposure": float(self.avoidable_exposure),
            "metadata": dict(self.metadata),
        }


@dataclass
class JointExposureRecord:
    template_name: str
    matched_categories: list[str]
    category_scores: dict[str, float]
    coverage: float
    template_weight: float
    joint_score: float
    activated: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "template_name": self.template_name,
            "matched_categories": list(self.matched_categories),
            "category_scores": {key: float(value) for key, value in self.category_scores.items()},
            "coverage": float(self.coverage),
            "template_weight": float(self.template_weight),
            "joint_score": float(self.joint_score),
            "activated": bool(self.activated),
            "metadata": dict(self.metadata),
        }


@dataclass
class ExposureResult:
    estimator: str
    estimator_type: str
    total_exposure: float
    raw_score: float
    sensitivity_weighted_exposure: float
    avoidable_exposure: float
    joint_exposure: float
    metadata_exposure: float
    unit_exposures: list[UnitExposureFeatures]
    entity_exposures: list[dict[str, Any]]
    joint_exposures: list[JointExposureRecord]
    metadata_exposure_details: dict[str, Any]
    weights: dict[str, float]
    warnings: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator,
            "estimator_type": self.estimator_type,
            "total_exposure": float(self.total_exposure),
            "raw_score": float(self.raw_score),
            "sensitivity_weighted_exposure": float(self.sensitivity_weighted_exposure),
            "avoidable_exposure": float(self.avoidable_exposure),
            "joint_exposure": float(self.joint_exposure),
            "metadata_exposure": float(self.metadata_exposure),
            "unit_exposures": [unit.to_dict() for unit in self.unit_exposures],
            "entity_exposures": [dict(entity) for entity in self.entity_exposures],
            "joint_exposures": [record.to_dict() for record in self.joint_exposures],
            "metadata_exposure_details": dict(self.metadata_exposure_details),
            "weights": {key: float(value) for key, value in self.weights.items()},
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }
