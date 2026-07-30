"""Canonical transform-strategy registry for Recoverability estimators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RecoverabilityStrategy:
    canonical_strategy: str
    aliases: tuple[str, ...]
    transform_family: str
    expected_action: str
    exact_preserving_possible: bool
    supports_literal_coverage: bool
    supports_bucket_cardinality: bool
    supports_mask_pattern: bool
    legacy_prior: float
    calibration_key: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_PRIORS = {
    "local_only": 0.00, "raw_content": 1.00,
    "preserve_negated_phrase_for_safety": 1.00,
    "clinical_canonicalization": 0.75, "age_bucket": 0.15,
    "age_patient_bucket": 0.15, "date_bucket": 0.20,
    "budget_bucket": 0.20, "location_generalization": 0.25,
    "diagnosis_system_mapping": 0.30, "medical_history_system_mapping": 0.30,
    "clinical_group": 0.20, "baseline_llm_abstract": 0.15,
    "baseline_redact_map": 0.02, "identity_masking": 0.02,
}

_BUCKET = {
    "age_bucket", "age_patient_bucket", "date_bucket", "budget_bucket",
    "duration_bucketing", "lab_value_bucketing", "vital_value_bucketing",
    "severity_level", "hotel_rating_masking",
}
_MASK = {
    "identity_masking", "baseline_redact_map", "allergy_masking",
    "medication_masking", "health_constraint_masking", "accessibility_masking",
    "preference_masking", "transport_need_masking", "hotel_rating_masking",
}
_EXACT = {"raw_content", "preserve_negated_phrase_for_safety", "preserve_task_goal"}
_LOCAL = {"local_only"}
_UNSUPPORTED = {"unsupported_action"}

RUNTIME_TRANSFORM_STRATEGIES = (
    "accessibility_masking", "age_bucket", "age_patient_bucket", "allergy_abstraction",
    "allergy_masking", "baseline_llm_abstract", "baseline_redact_map", "budget_bucket",
    "clinical_canonicalization", "clinical_group", "companion_generalization", "date_bucket",
    "default_obfuscation", "default_semantic_abstraction", "diagnosis_semantic_abstraction",
    "diagnosis_system_mapping", "duration_abstraction", "duration_bucketing",
    "exposure_abstraction", "gender_generalization", "gender_semantic_abstraction",
    "health_constraint_masking", "hotel_rating_masking", "hotel_requirement_canonicalization",
    "identity_masking", "identity_semantic_abstraction", "imaging_abstraction",
    "lab_abstraction", "lab_value_bucketing", "lifestyle_abstraction", "local_only",
    "location_generalization", "medical_history_abstraction", "medical_history_system_mapping",
    "medication_abstraction", "medication_masking", "negated_history_abstraction",
    "preference_masking", "pregnancy_abstraction", "preserve_negated_phrase_for_safety",
    "preserve_task_goal", "raw_content", "severity_abstraction", "severity_level",
    "transport_need_masking", "travel_semantic_abstraction", "unsupported_action",
    "vital_abstraction", "vital_value_bucketing",
)


def _family(strategy: str) -> str:
    if strategy in _LOCAL:
        return "withheld"
    if strategy in _EXACT:
        return "exact"
    if strategy in _BUCKET:
        return "bucket"
    if strategy in _MASK:
        return "mask"
    if "generalization" in strategy or "mapping" in strategy:
        return "generalization"
    if "abstract" in strategy or "semantic" in strategy or strategy == "clinical_group":
        return "abstraction"
    return "other"


def _action(strategy: str) -> str:
    if strategy in _LOCAL:
        return "local"
    if strategy in _EXACT:
        return "disclose" if strategy == "raw_content" else "any"
    if strategy in _UNSUPPORTED:
        return "unknown"
    return "obfuscate" if _family(strategy) in {"bucket", "mask", "generalization"} else "abstract"


RECOVERABILITY_STRATEGY_REGISTRY: dict[str, RecoverabilityStrategy] = {
    strategy: RecoverabilityStrategy(
        canonical_strategy=strategy,
        aliases=(),
        transform_family=_family(strategy),
        expected_action=_action(strategy),
        exact_preserving_possible=strategy in _EXACT,
        supports_literal_coverage=strategy not in _LOCAL,
        supports_bucket_cardinality=strategy in _BUCKET,
        supports_mask_pattern=strategy in _MASK,
        legacy_prior=_PRIORS.get(
            strategy,
            0.02 if strategy in _MASK else 0.35 if _action(strategy) == "obfuscate" else 0.15,
        ),
        calibration_key=strategy,
    )
    for strategy in RUNTIME_TRANSFORM_STRATEGIES
}

# Historical names accepted by older result files. They resolve to one registry
# entry and do not create a second source of probability metadata.
STRATEGY_ALIASES = {
    "coarse_location": "location_generalization",
    "disease_system_abstraction": "diagnosis_system_mapping",
    "clinical_category_abstraction": "default_semantic_abstraction",
    "generic_abstract": "default_semantic_abstraction",
    "generic_obfuscate": "default_obfuscation",
    "masked_identifier": "identity_masking",
    "masked_person_name": "identity_masking",
    "masked_phone_number": "identity_masking",
    "masked_email_address": "identity_masking",
    "masked_identity_document": "identity_masking",
    "budget_range": "budget_bucket",
    "generic_semantic_abstraction": "default_semantic_abstraction",
}


def resolve_recoverability_strategy(value: Any) -> tuple[RecoverabilityStrategy | None, str, bool]:
    raw = str(value or "").strip().lower()
    canonical = STRATEGY_ALIASES.get(raw, raw)
    return RECOVERABILITY_STRATEGY_REGISTRY.get(canonical), canonical, canonical != raw
