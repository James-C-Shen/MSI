"""Fast rule/prior recoverability feature for Fast-TIE."""

from __future__ import annotations

from typing import Any

from te_msi.exposure.utils import clamp, normalize_text, transform_metadata


RECOVERABILITY_PRIORS = {
    "local_only": 0.00,
    "raw_content": 1.00,
    "preserve_negated_phrase_for_safety": 1.00,
    "clinical_canonicalization": 0.75,
    "age_bucket": 0.15,
    "date_bucket": 0.20,
    "budget_range": 0.20,
    "coarse_location": 0.25,
    "disease_system_abstraction": 0.30,
    "clinical_category_abstraction": 0.20,
    "clinical_group": 0.20,
    "generic_abstract": 0.15,
    "generic_obfuscate": 0.35,
    "masked_identifier": 0.02,
    "masked_person_name": 0.02,
    "masked_phone_number": 0.02,
    "masked_email_address": 0.02,
    "masked_identity_document": 0.02,
    "identity_masking": 0.02,
    "budget_bucket": 0.20,
    "location_generalization": 0.25,
    "baseline_llm_abstract": 0.15,
    "baseline_redact_map": 0.02,
}


def estimate_fast_recoverability(
    unit: dict[str, Any],
    allocated_unit: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    action = str(allocated_unit.get("action", "local") or "local")
    visible = bool(allocated_unit.get("visible_to_cloud", action != "local"))
    raw = normalize_text(unit.get("raw_content", allocated_unit.get("raw_content")))
    transformed = normalize_text(allocated_unit.get("transformed_content"))
    transform = transform_metadata(allocated_unit)
    strategy = str(transform.get("strategy", "") or "")

    if action == "local" or not visible:
        score, reason = 0.0, "local_only"
    elif action == "retain":
        score, reason = 1.0, "retain_raw_content"
    elif bool(transform.get("preserves_exact_value")):
        score, reason = 1.0, "transform_preserves_exact_value"
    elif raw and raw == transformed:
        score, reason = 1.0, "transformed_content_matches_raw"
    elif raw and raw in transformed:
        score, reason = 0.90, "transformed_content_contains_raw"
    else:
        default = 0.15 if action == "abstract" else 0.35 if action == "obfuscate" else 0.0
        score, reason = RECOVERABILITY_PRIORS.get(strategy, default), "strategy_prior"
    return clamp(score), {
        "reason": reason,
        "strategy": strategy,
        "source": "rule_or_strategy_prior",
    }
