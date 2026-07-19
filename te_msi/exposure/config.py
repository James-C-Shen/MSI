"""Configuration for Fast-TIE v1."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class FastTIEConfig:
    alpha_visibility: float = 0.4117647058823529
    alpha_recoverability: float = 0.29411764705882354
    alpha_semantic: float = 0.29411764705882354
    # Kept for serialized diagnostic output; it never contributes to TIE.
    alpha_inference: float = 0.0
    lambda_sensitive: float = 0.50
    lambda_avoidable: float = 0.25
    lambda_joint: float = 0.20
    lambda_metadata: float = 0.05
    kappa: float = 2.0
    epsilon: float = 1e-8
    semantic_embedding_weight: float = 0.70
    semantic_strategy_weight: float = 0.30
    metadata_request_token_reference: int = 256
    enable_semantic_embeddings: bool = True
    enable_indirect_inference: bool = True
    enable_joint_exposure: bool = True
    enable_metadata_exposure: bool = True
    embedding_model_path: str | None = None
    exposure_aggregation_level: str = "mention"
    recoverability_mode: str = "legacy_v1"
    recoverability_total_component: str = "legacy_proxy"
    recoverability_use_actual_request: bool = True
    recoverability_use_entity_context: bool = True
    recoverability_unknown_strategy_policy: str = "warn"
    recoverability_attacker_profile_id: str = "medqa_closed_set_white_box_v1"
    recoverability_calibration_path: str | None = None
    recoverability_gbt_artifact_path: str | None = None
    recoverability_gbt_candidate_universe_path: str | None = None
    recoverability_gbt_strict: bool = True
    recoverability_gbt_fallback: str = "error"
    recoverability_version: str = "recoverability_v2"
    local_exposure_mode: str | None = None
    strict_request_aware_recoverability: bool = False

    # --- New semantic backend controls ---
    semantic_backend_mode: str = "auto"
    semantic_device: str = "cpu"
    strict_real_semantic_backend: bool = False
    semantic_local_files_only: bool = True

    _VALID_BACKEND_MODES = {"auto", "sentence_transformers", "transformers"}

    def validate(self) -> None:
        alpha_values = [
            self.alpha_visibility,
            self.alpha_recoverability,
            self.alpha_semantic,
            self.alpha_inference,
        ]
        lambda_values = [
            self.lambda_sensitive,
            self.lambda_avoidable,
            self.lambda_joint,
            self.lambda_metadata,
        ]
        all_weights = alpha_values + lambda_values + [
            self.semantic_embedding_weight,
            self.semantic_strategy_weight,
        ]
        if any(value < 0 or not math.isfinite(value) for value in all_weights):
            raise ValueError("Fast-TIE weights must be finite and non-negative")
        if not math.isclose(sum(alpha_values), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Fast-TIE alpha weights must sum to 1")
        if not math.isclose(self.alpha_inference, 0.0, abs_tol=1e-12):
            raise ValueError("alpha_inference must be 0: inference is diagnostic-only")
        if not math.isclose(sum(lambda_values), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Fast-TIE lambda weights must sum to 1")
        if self.kappa <= 0 or not math.isfinite(self.kappa):
            raise ValueError("Fast-TIE kappa must be finite and greater than 0")
        if self.epsilon <= 0 or not math.isfinite(self.epsilon):
            raise ValueError("Fast-TIE epsilon must be finite and greater than 0")
        if self.metadata_request_token_reference <= 0:
            raise ValueError("metadata_request_token_reference must be greater than 0")
        if self.semantic_backend_mode not in self._VALID_BACKEND_MODES:
            raise ValueError(
                f"semantic_backend_mode must be one of {sorted(self._VALID_BACKEND_MODES)}, "
                f"got {self.semantic_backend_mode!r}"
            )
        if self.exposure_aggregation_level not in {"mention", "entity"}:
            raise ValueError("exposure_aggregation_level must be 'mention' or 'entity'")
        if self.recoverability_mode not in {"legacy_v1", "request_aware_v2", "learned_gbt_v1"}:
            raise ValueError("invalid recoverability_mode")
        if self.recoverability_gbt_fallback not in {"error", "hierarchical_calibration", "legacy_v1"}:
            raise ValueError("invalid recoverability_gbt_fallback")
        if self.recoverability_mode == "learned_gbt_v1" and not self.recoverability_gbt_artifact_path:
            raise ValueError("learned_gbt_v1 requires recoverability_gbt_artifact_path")
        if self.recoverability_total_component not in {
            "legacy_proxy", "observation_absolute", "residual_over_direct", "diagnostic_only",
        }:
            raise ValueError("invalid recoverability_total_component")
        if self.recoverability_unknown_strategy_policy not in {"warn", "error", "legacy_fallback"}:
            raise ValueError("invalid recoverability_unknown_strategy_policy")
        if self.recoverability_version != "recoverability_v2":
            raise ValueError("recoverability_version must be 'recoverability_v2'")
        if self.local_exposure_mode not in {None, "legacy_indirect_only", "boundary_aware"}:
            raise ValueError("local_exposure_mode must be None, 'legacy_indirect_only', or 'boundary_aware'")

    def resolved_local_exposure_mode(self) -> str:
        if self.local_exposure_mode is not None:
            return self.local_exposure_mode
        return "boundary_aware" if self.recoverability_mode in {"request_aware_v2", "learned_gbt_v1"} else "legacy_indirect_only"
