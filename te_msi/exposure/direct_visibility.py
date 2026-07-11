"""Rule-based direct visibility feature for Fast-TIE."""

from __future__ import annotations

from typing import Any

from te_msi.exposure.utils import clamp, normalize_text, transform_metadata


DIRECT_VISIBILITY_PRIORS = {
    "local_only": 0.00,
    "raw_content": 1.00,
    "masked_identifier": 0.05,
    "masked_person_name": 0.05,
    "masked_phone_number": 0.05,
    "masked_email_address": 0.05,
    "masked_identity_document": 0.05,
    "identity_masking": 0.05,
    "age_bucket": 0.35,
    "date_bucket": 0.30,
    "budget_range": 0.35,
    "coarse_location": 0.40,
    "clinical_category_abstraction": 0.25,
    "clinical_group": 0.25,
    "disease_system_abstraction": 0.35,
    "generic_abstract": 0.25,
    "clinical_canonicalization": 0.70,
    "generic_obfuscate": 0.50,
    "budget_bucket": 0.35,
    "location_generalization": 0.40,
    "preserve_negated_phrase_for_safety": 1.00,
    "baseline_llm_abstract": 0.25,
    "baseline_redact_map": 0.05,
}


def estimate_direct_visibility(
    unit: dict[str, Any],
    allocated_unit: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    action = str(allocated_unit.get("action", "local") or "local")
    visible = bool(allocated_unit.get("visible_to_cloud", action != "local"))
    raw = normalize_text(unit.get("raw_content", allocated_unit.get("raw_content")))
    transformed = normalize_text(allocated_unit.get("transformed_content"))
    transform = transform_metadata(allocated_unit)
    strategy = str(transform.get("strategy", "") or "")
    matches = bool(raw and transformed and raw == transformed)
    contains = bool(raw and transformed and raw in transformed)

    if action == "local" or not visible:
        score, reason = 0.0, "local_only"
    elif action == "retain":
        score, reason = 1.0, "retain_raw_content"
    elif bool(transform.get("preserves_exact_value")):
        score, reason = 1.0, "transform_preserves_exact_value"
    elif matches:
        score, reason = 1.0, "transformed_content_matches_raw"
    elif contains:
        score, reason = 0.85, "transformed_content_contains_raw"
    else:
        default = 0.25 if action == "abstract" else 0.50 if action == "obfuscate" else 0.0
        score, reason = DIRECT_VISIBILITY_PRIORS.get(strategy, default), "strategy_prior"
    return clamp(score), {
        "reason": reason,
        "strategy": strategy,
        "raw_matches_transformed": matches,
        "raw_contained_in_transformed": contains,
    }
