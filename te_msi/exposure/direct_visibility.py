"""Rule-based direct visibility feature for Fast-TIE.

The estimator first checks the actual cloud request when one is available.
This allows Fast-TIE to detect boundary leakage, such as a LOCAL value that is
accidentally reintroduced through the instruction, another information unit,
or the final request-building process.

When the actual cloud request is unavailable, the estimator falls back to the
selected action, transformed value, structured-value coverage, and transform
strategy priors.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.exposure.utils import (
    clamp,
    normalize_text,
    transform_metadata,
)


VALID_ACTIONS = {
    "local",
    "abstract",
    "obfuscate",
    "retain",
}


# Stable behavior contract for the request-boundary-aware estimator. Bumping
# this value requires a corresponding acceptance review; it is intentionally
# independent of the broader Fast-TIE estimator version.
DIRECT_VISIBILITY_ESTIMATOR_VERSION = "direct_visibility_v2"


ACTION_ALIASES = {
    "0": "local",
    "1": "abstract",
    "2": "obfuscate",
    "3": "retain",

    "cloud": "retain",

    "action.local": "local",
    "action.abstract": "abstract",
    "action.obfuscate": "obfuscate",
    "action.retain": "retain",

    "informationaction.local": "local",
    "informationaction.abstract": "abstract",
    "informationaction.obfuscate": "obfuscate",
    "informationaction.retain": "retain",
}


DIRECT_VISIBILITY_PRIORS = {
    "local_only": 0.00,
    "raw_content": 1.00,

    # Masking and redaction.
    "masked_identifier": 0.05,
    "masked_person_name": 0.05,
    "masked_phone_number": 0.05,
    "masked_email_address": 0.05,
    "masked_identity_document": 0.05,
    "identity_masking": 0.05,
    "baseline_redact_map": 0.05,

    # Bucketing and generalization.
    "age_bucket": 0.35,
    "date_bucket": 0.30,
    "budget_range": 0.35,
    "budget_bucket": 0.35,
    "coarse_location": 0.40,
    "location_generalization": 0.40,

    # Clinical abstractions.
    "clinical_category_abstraction": 0.25,
    "clinical_group": 0.25,
    "disease_system_abstraction": 0.35,
    "clinical_canonicalization": 0.70,

    # Generic fallbacks.
    "generic_abstract": 0.25,
    "generic_obfuscate": 0.50,

    # Exact-preserving transformations.
    "preserve_negated_phrase_for_safety": 1.00,
    "preserve_task_goal": 1.00,

    # Baselines.
    "baseline_llm_abstract": 0.25,
}


# Map the strategy names emitted by transforms.py to the canonical Fast-TIE
# prior names. This avoids silently falling back to action-level defaults.
STRATEGY_PRIOR_ALIASES = {
    # Abstract strategies.
    "identity_semantic_abstraction": "generic_abstract",
    "age_patient_bucket": "age_bucket",
    "gender_semantic_abstraction": "generic_abstract",
    "diagnosis_semantic_abstraction": "generic_abstract",
    "medical_history_abstraction": "generic_abstract",
    "negated_history_abstraction": "clinical_category_abstraction",
    "medication_abstraction": "generic_abstract",
    "allergy_abstraction": "generic_abstract",
    "lab_abstraction": "generic_abstract",
    "vital_abstraction": "generic_abstract",
    "imaging_abstraction": "generic_abstract",
    "duration_abstraction": "generic_abstract",
    "severity_abstraction": "generic_abstract",
    "pregnancy_abstraction": "generic_abstract",
    "lifestyle_abstraction": "generic_abstract",
    "exposure_abstraction": "generic_abstract",
    "travel_semantic_abstraction": "generic_abstract",
    "default_semantic_abstraction": "generic_abstract",

    # Obfuscation strategies.
    "default_obfuscation": "generic_obfuscate",
    "gender_generalization": "generic_obfuscate",
    "medical_history_system_mapping": "disease_system_abstraction",
    "diagnosis_system_mapping": "disease_system_abstraction",
    "lab_value_bucketing": "generic_obfuscate",
    "vital_value_bucketing": "generic_obfuscate",
    "duration_bucketing": "generic_obfuscate",
    "severity_level": "generic_obfuscate",

    # Masking strategies.
    "medication_masking": "masked_identifier",
    "allergy_masking": "masked_identifier",
    "hotel_rating_masking": "masked_identifier",
    "health_constraint_masking": "masked_identifier",
    "accessibility_masking": "masked_identifier",
    "preference_masking": "masked_identifier",
    "transport_need_masking": "masked_identifier",

    # Travel transformations.
    "hotel_requirement_canonicalization": "generic_obfuscate",
    "companion_generalization": "generic_obfuscate",
}


STRUCTURED_IDENTIFIER_CATEGORIES = {
    "account_number",
    "email_address",
    "id_doc",
    "phone_number",
}


NUMERIC_CATEGORIES = {
    "age",
    "budget",
    "date",
    "duration",
    "lab_result",
    "severity",
    "travel_date",
    "vital_sign",
}


def parse_bool(
    value: Any,
    default: bool = False,
) -> bool:
    """Safely parse common JSON, YAML, and CLI boolean representations.

    Python's ``bool("false")`` evaluates to True, so direct ``bool()`` casting
    must not be used for externally loaded configuration values.
    """

    if value is None:
        return default

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {
            "true",
            "1",
            "yes",
            "y",
            "on",
        }:
            return True

        if normalized in {
            "false",
            "0",
            "no",
            "n",
            "off",
            "",
        }:
            return False

    return default


def normalize_action(value: Any) -> str:
    """Normalize enum, integer, and string action representations."""

    if hasattr(value, "value"):
        value = value.value

    normalized = str(value or "local").strip().lower()

    return ACTION_ALIASES.get(
        normalized,
        normalized,
    )


def _raw_content(
    unit: dict[str, Any],
    allocated_unit: dict[str, Any],
) -> Any:
    """Read the original value using supported TE-MSI schema variants."""

    for container in (
        unit,
        allocated_unit,
    ):
        for key in (
            "raw_content",
            "text",
            "content",
            "value",
        ):
            if container.get(key) is not None:
                return container[key]

    return None


def _category(
    unit: dict[str, Any],
    allocated_unit: dict[str, Any],
) -> str:
    """Read and normalize the information-unit semantic category."""

    value = unit.get(
        "semantic_category",
        unit.get(
            "category",
            allocated_unit.get(
                "semantic_category",
                allocated_unit.get(
                    "category",
                    "unknown",
                ),
            ),
        ),
    )

    raw_content = unit.get("raw_content", unit.get("text", allocated_unit.get("raw_content", "")))
    return normalize_semantic_category(value, text=str(raw_content or ""))


def _contains_complete_value(
    raw: str,
    visible_text: str,
) -> bool:
    """Return whether the complete normalized raw value is directly visible.

    Short ASCII values use token boundaries to avoid false positives such as
    raw="AI" matching the middle of "train". Longer values and CJK strings use
    normalized substring matching.
    """

    if not raw or not visible_text:
        return False

    if (
        raw.isascii()
        and len(raw) <= 3
        and re.fullmatch(r"[a-z0-9_+\-]+", raw)
    ):
        pattern = rf"(?<!\w){re.escape(raw)}(?!\w)"

        return re.search(
            pattern,
            visible_text,
        ) is not None

    return raw in visible_text


def _ordered_character_coverage(
    raw: str,
    transformed: str,
) -> float:
    """Estimate literal coverage for partially masked identifiers.

    Non-alphanumeric mask characters are removed before comparison. The score
    is the fraction of original alphanumeric characters that remain visible in
    the transformed representation.
    """

    raw_compact = "".join(
        character
        for character in raw
        if character.isalnum()
    )

    transformed_compact = "".join(
        character
        for character in transformed
        if character.isalnum()
    )

    if not raw_compact or not transformed_compact:
        return 0.0

    matcher = difflib.SequenceMatcher(
        a=raw_compact,
        b=transformed_compact,
        autojunk=False,
    )

    matched_characters = sum(
        block.size
        for block in matcher.get_matching_blocks()
    )

    return clamp(
        matched_characters / len(raw_compact)
    )


def _numeric_token_coverage(
    raw: str,
    transformed: str,
) -> float:
    """Measure exact numeric components retained after transformation.

    Examples:

    - ``2026-07-08 -> July 2026`` retains one of three numeric components.
    - ``CD4=123 -> CD4 about 120`` does not retain the exact value 123.
    - ``age 65 -> patient aged 65`` retains the complete numeric value.
    """

    raw_tokens = re.findall(
        r"\d+(?:\.\d+)?",
        raw,
    )

    if not raw_tokens:
        return 0.0

    transformed_tokens = set(
        re.findall(
            r"\d+(?:\.\d+)?",
            transformed,
        )
    )

    retained = sum(
        1
        for token in raw_tokens
        if token in transformed_tokens
    )

    return clamp(
        retained / len(raw_tokens)
    )


def _partial_direct_coverage(
    raw: str,
    transformed: str,
    category: str,
) -> tuple[float, str | None]:
    """Estimate category-aware literal coverage.

    This intentionally handles only structured identifiers and numeric values.
    Free-text and semantic entity abstractions continue to use strategy priors,
    avoiding duplicate counting with the semantic-preservation component.
    """

    if not raw or not transformed:
        return 0.0, None

    if category in STRUCTURED_IDENTIFIER_CATEGORIES:
        return (
            _ordered_character_coverage(
                raw,
                transformed,
            ),
            "structured_character_coverage",
        )

    if category in NUMERIC_CATEGORIES:
        return (
            _numeric_token_coverage(
                raw,
                transformed,
            ),
            "numeric_token_coverage",
        )

    return 0.0, None


def _strategy_prior(
    action: str,
    strategy: str,
) -> tuple[float, str, str | None]:
    """Resolve a canonical strategy prior and report its source."""

    canonical_strategy = STRATEGY_PRIOR_ALIASES.get(
        strategy,
        strategy,
    )

    if canonical_strategy in DIRECT_VISIBILITY_PRIORS:
        source = (
            "strategy_prior"
            if canonical_strategy == strategy
            else "strategy_alias_prior"
        )

        return (
            DIRECT_VISIBILITY_PRIORS[canonical_strategy],
            source,
            canonical_strategy,
        )

    action_defaults = {
        "abstract": 0.25,
        "obfuscate": 0.50,
    }

    # Unknown visible transformations must not silently become zero exposure.
    return (
        action_defaults.get(
            action,
            1.0,
        ),
        "action_default_prior",
        None,
    )


def estimate_direct_visibility(
    unit: dict[str, Any],
    allocated_unit: dict[str, Any],
    *,
    cloud_request_text: str | None = None,
) -> tuple[float, dict[str, Any]]:
    """Estimate unit-level direct visibility in ``[0, 1]``.

    The final cloud request is treated as the highest-authority observation
    boundary when it is supplied.

    Args:
        unit:
            Original information-unit record held locally.

        allocated_unit:
            Selected action, transformed representation, visibility flag, and
            transformation metadata.

        cloud_request_text:
            Optional final request actually sent to the cloud model.

    Returns:
        A pair ``(score, metadata)``. Metadata records the rule, prior, or
        boundary observation used to produce the score.
    """

    action = normalize_action(
        allocated_unit.get(
            "action",
            "local",
        )
    )

    expected_visible = action != "local"

    declared_visible = parse_bool(
        allocated_unit.get(
            "visible_to_cloud",
        ),
        default=expected_visible,
    )

    visibility_conflict = (
        declared_visible != expected_visible
    )

    raw_value = _raw_content(
        unit,
        allocated_unit,
    )

    raw = normalize_text(
        raw_value
    )

    transformed_value = allocated_unit.get(
        "transformed_content"
    )

    transformed = normalize_text(
        transformed_value
    )

    category = _category(
        unit,
        allocated_unit,
    )

    transform = transform_metadata(
        allocated_unit
    )

    strategy = str(
        transform.get(
            "strategy",
            "",
        )
        or ""
    ).strip().lower()

    preserves_exact_value = parse_bool(
        transform.get(
            "preserves_exact_value",
        ),
        default=False,
    )

    matches = bool(
        raw
        and transformed
        and raw == transformed
    )

    contains = bool(
        raw
        and transformed
        and _contains_complete_value(
            raw,
            transformed,
        )
    )

    request_supplied = (
        cloud_request_text is not None
    )

    normalized_request = (
        normalize_text(
            cloud_request_text
        )
        if request_supplied
        else ""
    )

    raw_in_request = bool(
        raw
        and normalized_request
        and _contains_complete_value(
            raw,
            normalized_request,
        )
    )

    transformed_in_request = bool(
        transformed
        and normalized_request
        and _contains_complete_value(
            transformed,
            normalized_request,
        )
    )

    partial_coverage, partial_method = (
        _partial_direct_coverage(
            raw,
            transformed,
            category,
        )
    )

    prior, prior_source, canonical_strategy = (
        _strategy_prior(
            action,
            strategy,
        )
    )

    # The actual cloud request has the highest authority.
    if raw_in_request:
        score = 1.0
        reason = "raw_value_found_in_cloud_request"

    elif action not in VALID_ACTIONS:
        # Unknown actions remain conservative even when a final request was
        # supplied and neither the raw nor transformed value was found.
        score = 1.0
        reason = "unknown_action_conservative_fallback"

    elif request_supplied and not transformed_in_request:
        # Neither the raw value nor the selected transformed representation is
        # present in the final request. Therefore this IU did not contribute
        # direct content to this specific cloud request.
        score = 0.0

        if action == "local" or not declared_visible:
            reason = "local_or_not_visible_and_no_request_leak"
        else:
            reason = "allocated_value_not_found_in_cloud_request"

    elif not request_supplied and (
        action == "local"
        or not declared_visible
    ):
        score = 0.0
        reason = "local_or_not_visible"

    elif action == "retain":
        score = 1.0
        reason = "retain_raw_content"

    elif preserves_exact_value:
        score = 1.0
        reason = "transform_preserves_exact_value"

    elif matches:
        score = 1.0
        reason = "transformed_content_matches_raw"

    elif contains:
        # The complete raw value remains visible even if surrounded by
        # additional text.
        score = 1.0
        reason = "transformed_content_contains_full_raw_value"

    else:
        score = max(
            prior,
            partial_coverage,
        )

        if partial_coverage > prior:
            reason = "partial_coverage"
        else:
            reason = prior_source

    return clamp(score), {
        "estimator_version": DIRECT_VISIBILITY_ESTIMATOR_VERSION,
        "reason": reason,

        "action": action,
        "semantic_category": category,

        "strategy": strategy,
        "canonical_strategy": canonical_strategy,

        "declared_visible_to_cloud": declared_visible,
        "expected_visible_to_cloud": expected_visible,
        "visibility_conflict": visibility_conflict,

        "request_boundary_checked": request_supplied,
        "raw_value_found_in_cloud_request": raw_in_request,
        "transformed_value_found_in_cloud_request": (
            transformed_in_request
        ),

        "raw_matches_transformed": matches,
        "raw_contained_in_transformed": contains,

        "preserves_exact_value_metadata": (
            preserves_exact_value
        ),

        "partial_coverage": partial_coverage,
        "partial_coverage_method": partial_method,

        "strategy_prior": prior,
        "strategy_prior_source": prior_source,

        "missing_raw_content": (
            raw_value is None
            or raw == ""
        ),

        "missing_transformed_content": (
            transformed_value is None
        ),
    }
