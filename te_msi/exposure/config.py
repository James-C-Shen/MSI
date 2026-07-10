"""Configuration for Fast-TIE v1."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class FastTIEConfig:
    alpha_visibility: float = 0.35
    alpha_recoverability: float = 0.25
    alpha_semantic: float = 0.25
    alpha_inference: float = 0.15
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
        if not math.isclose(sum(lambda_values), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Fast-TIE lambda weights must sum to 1")
        if self.kappa <= 0 or not math.isfinite(self.kappa):
            raise ValueError("Fast-TIE kappa must be finite and greater than 0")
        if self.epsilon <= 0 or not math.isfinite(self.epsilon):
            raise ValueError("Fast-TIE epsilon must be finite and greater than 0")
        if self.metadata_request_token_reference <= 0:
            raise ValueError("metadata_request_token_reference must be greater than 0")
