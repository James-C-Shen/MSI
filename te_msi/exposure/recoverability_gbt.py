"""Online Gradient-Boosting Student for three-channel Recoverability."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Iterable

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline

from te_msi.exposure.recoverability_features import (
    FEATURE_SCHEMA_VERSION,
    OBSERVATION_FEATURES,
    PRIOR_FEATURES,
    TARGET_FEATURES,
    feature_schema_artifact,
)


ESTIMATOR_VERSION = "recoverability_gbt_student_v1"
CHANNELS = ("prior", "target", "observation")


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


@dataclass
class GBTRecoverabilityArtifactMetadata:
    artifact_version: str = ESTIMATOR_VERSION
    created_at: str = ""
    git_commit: str = ""
    dataset_hashes: dict[str, str] = field(default_factory=dict)
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    feature_schema_hash: str = ""
    attacker_profile_id: str = ""
    candidate_count_policy: int = 16
    teacher_model_profile: str = ""
    prompt_version: str = ""
    scorer_version: str = ""
    split_hash: str = ""
    temperature_artifact_hash: str = ""
    tokenizer: str = ""
    locator_mode: str = "request_only"
    sklearn_version: str = ""
    python_version: str = ""
    status: str = "experimental"
    channel_hyperparameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    residual_error_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)
    training_counts: dict[str, int] = field(default_factory=dict)
    partition_counts: dict[str, int] = field(default_factory=dict)
    deterministic_rule_counts: dict[str, int] = field(default_factory=dict)
    validation_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    test_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    student_calibration_method: str = "isotonic_regression_v1"
    student_calibration_counts: dict[str, int] = field(default_factory=dict)
    compatible_recoverability_mode: str = "learned_gbt_v1"
    artifact_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GBTRecoverabilityEstimate:
    p_prior_hat: float | None
    p_target_hat: float | None
    p_obs_hat: float | None
    prior_source: str
    target_source: str
    observation_source: str
    prior_hard_rule_applied: bool = False
    target_hard_rule_applied: bool = False
    observation_hard_rule_applied: bool = False
    estimator_version: str = ESTIMATOR_VERSION
    artifact_hash: str = ""
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    attacker_profile_id: str = ""
    candidate_count_policy: int = 16
    warnings: list[str] = field(default_factory=list)
    compatibility_status: str = "compatible"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _matrix(rows: Iterable[dict[str, Any]], feature_names: tuple[str, ...]) -> np.ndarray:
    schema = feature_schema_artifact()
    categorical_names = set(schema["categorical_features"])
    boolean_names = set(schema["boolean_features"])
    matrix: list[list[Any]] = []
    for row in rows:
        values: list[Any] = []
        for name in feature_names:
            value = row.get(name)
            if name in categorical_names:
                values.append(str(value) if value not in {None, ""} else np.nan)
            elif name in boolean_names:
                values.append(float(bool(value)) if value is not None else np.nan)
            else:
                try:
                    parsed = float(value)
                except (TypeError, ValueError):
                    parsed = np.nan
                values.append(parsed if math.isfinite(parsed) else np.nan)
        matrix.append(values)
    return np.asarray(matrix, dtype=object)


class GBTRecoverabilityEstimator:
    """Three independent regressors plus request-boundary hard rules."""

    channel_features = {
        "prior": tuple(PRIOR_FEATURES),
        "target": tuple(TARGET_FEATURES),
        "observation": tuple(OBSERVATION_FEATURES),
    }

    def __init__(
        self,
        models: dict[str, Pipeline],
        metadata: GBTRecoverabilityArtifactMetadata,
        calibrators: dict[str, IsotonicRegression | None] | None = None,
    ) -> None:
        missing = set(CHANNELS) - set(models)
        if missing:
            raise ValueError(f"Missing GBT channel models: {sorted(missing)}")
        self.models = models
        self.metadata = metadata
        self.calibrators = {
            channel: (calibrators or {}).get(channel)
            for channel in CHANNELS
        }
        self.gbt_predict_calls = 0

    def _predict_channel_uncalibrated(
        self,
        channel: str,
        features: dict[str, Any] | None,
    ) -> float | None:
        if features is None:
            return None
        matrix = _matrix([features], self.channel_features[channel])
        prediction = float(self.models[channel].predict(matrix)[0])
        self.gbt_predict_calls += 1
        return min(1.0, max(0.0, _sigmoid(prediction)))

    def _predict_channel(self, channel: str, features: dict[str, Any] | None) -> float | None:
        value = self._predict_channel_uncalibrated(channel, features)
        if value is None:
            return None
        calibrator = self.calibrators.get(channel)
        if calibrator is None:
            return value
        return min(1.0, max(0.0, float(calibrator.predict([value])[0])))

    def predict(
        self,
        *,
        prior_features: dict[str, Any],
        target_features: dict[str, Any],
        observation_features: dict[str, Any] | None,
        deterministic_evidence: dict[str, Any] | None = None,
    ) -> GBTRecoverabilityEstimate:
        evidence = deterministic_evidence or {}
        prior = self._predict_channel("prior", prior_features)
        target_exact = bool(evidence.get("target_exact_emitted"))
        target = 1.0 if target_exact else self._predict_channel("target", target_features)
        final_available = bool(evidence.get("final_observation_available", observation_features is not None))
        actual_request = bool(evidence.get("raw_in_actual_request"))
        same_entity = bool(evidence.get("same_entity_visible_elsewhere"))
        if not final_available:
            observation, observation_source, observation_hard = None, "unavailable", False
        elif actual_request:
            observation, observation_source, observation_hard = 1.0, "deterministic_actual_request", True
        elif same_entity:
            observation, observation_source, observation_hard = 1.0, "deterministic_same_entity", True
        else:
            observation = self._predict_channel("observation", observation_features)
            observation_source, observation_hard = "learned_gbt", False
        return GBTRecoverabilityEstimate(
            p_prior_hat=prior,
            p_target_hat=target,
            p_obs_hat=observation,
            prior_source="learned_gbt",
            target_source="deterministic_exact_target" if target_exact else "learned_gbt",
            observation_source=observation_source,
            target_hard_rule_applied=target_exact,
            observation_hard_rule_applied=observation_hard,
            artifact_hash=self.metadata.artifact_hash,
            feature_schema_version=self.metadata.feature_schema_version,
            attacker_profile_id=self.metadata.attacker_profile_id,
            candidate_count_policy=self.metadata.candidate_count_policy,
        )

    def assert_compatible(
        self,
        *,
        feature_schema_version: str = FEATURE_SCHEMA_VERSION,
        attacker_profile_id: str | None = None,
        candidate_count_policy: int | None = None,
        teacher_model_profile: str | None = None,
        prompt_version: str | None = None,
        scorer_version: str | None = None,
    ) -> None:
        expected = {
            "feature_schema_version": feature_schema_version,
            "attacker_profile_id": attacker_profile_id,
            "candidate_count_policy": candidate_count_policy,
            "teacher_model_profile": teacher_model_profile,
            "prompt_version": prompt_version,
            "scorer_version": scorer_version,
        }
        mismatches = [
            f"{name}: artifact={getattr(self.metadata, name)!r}, expected={value!r}"
            for name, value in expected.items()
            if value is not None and getattr(self.metadata, name) != value
        ]
        schema_hash = feature_schema_artifact()["schema_hash"]
        if self.metadata.feature_schema_hash and self.metadata.feature_schema_hash != schema_hash:
            mismatches.append("feature_schema_hash does not match runtime schema")
        if mismatches:
            raise ValueError("Incompatible Recoverability GBT artifact: " + "; ".join(mismatches))

    @classmethod
    def load(cls, path: str, **compatibility: Any) -> "GBTRecoverabilityEstimator":
        from te_msi.exposure.recoverability_gbt_artifact import load_gbt_estimator
        return load_gbt_estimator(path, **compatibility)
