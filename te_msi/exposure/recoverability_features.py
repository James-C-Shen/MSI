"""Online-safe, channel-specific features for Recoverability GBT v1."""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import re
import string
from typing import Any

from te_msi.audit.recoverability_candidate_universe import lookup_candidate_universe
from te_msi.audit.recoverability_gbt_split import infer_dataset
from te_msi.audit.utils import stable_hash
from te_msi.categories import normalize_semantic_category
from te_msi.exposure.direct_visibility import (
    _contains_complete_value,
    estimate_direct_visibility,
    normalize_action,
    parse_bool,
)


FEATURE_SCHEMA_VERSION = "recoverability_gbt_feature_schema_v1"

PRIOR_CATEGORICAL = (
    "dataset", "domain", "semantic_category", "attacker_profile_id", "candidate_support_bucket",
)
PRIOR_NUMERIC = (
    "configured_candidate_count", "effective_candidate_count", "available_decoy_count",
    "raw_char_length", "raw_token_length",
)
PRIOR_BOOLEAN = (
    "raw_contains_digit", "raw_contains_letters", "raw_contains_punctuation",
    "raw_numeric_type", "raw_identifier_like",
)
TARGET_CATEGORICAL_EXTRA = ("action", "transform_strategy", "emission_status")
TARGET_NUMERIC_EXTRA = (
    "current_mention_emitted_span_length", "transformed_char_length", "transformed_token_length",
    "raw_transformed_length_ratio", "char_overlap_ratio", "token_overlap_ratio",
    "normalized_edit_similarity", "prefix_preservation_ratio", "suffix_preservation_ratio",
    "digit_preservation_ratio", "alphabetic_preservation_ratio", "mask_character_count",
)
TARGET_BOOLEAN_EXTRA = (
    "visible_to_cloud", "transformed_value_exists", "current_mention_exact_emitted",
    "raw_substring_in_transformed", "transformed_substring_in_raw", "placeholder_flag",
    "bucket_strategy_flag", "generalization_flag", "canonicalization_flag",
    "exact_preserving_metadata",
)
OBSERVATION_CATEGORICAL_EXTRA = ("request_boundary_match_type",)
OBSERVATION_NUMERIC_EXTRA = (
    "direct_visibility_score", "partial_raw_coverage", "entity_mention_count",
    "visible_entity_mention_count", "local_entity_mention_count", "visible_child_count",
    "actual_request_char_length", "actual_request_token_length", "visible_iu_count",
    "disclosed_iu_count", "abstracted_iu_count", "obfuscated_iu_count", "local_iu_count",
    "same_category_visible_iu_count", "total_entity_count", "repeated_entity_count",
    "raw_request_lexical_overlap_ratio", "transformed_request_overlap_ratio",
    "prefix_request_coverage", "suffix_request_coverage", "numeric_request_coverage",
    "request_category_clue_count", "boundary_warning_count",
)
OBSERVATION_BOOLEAN_EXTRA = (
    "raw_in_actual_request", "same_entity_visible_elsewhere", "visible_parent_flag",
    "overlap_suppression_status", "emitted_via_parent_flag", "generic_collision_flag",
    "final_observation_available",
)

PRIOR_FEATURES = PRIOR_CATEGORICAL + PRIOR_NUMERIC + PRIOR_BOOLEAN
TARGET_FEATURES = PRIOR_FEATURES + TARGET_CATEGORICAL_EXTRA + TARGET_NUMERIC_EXTRA + TARGET_BOOLEAN_EXTRA
OBSERVATION_FEATURES = TARGET_FEATURES + OBSERVATION_CATEGORICAL_EXTRA + OBSERVATION_NUMERIC_EXTRA + OBSERVATION_BOOLEAN_EXTRA

FORBIDDEN_MODEL_FEATURE_TOKENS = (
    "probability", "logit", "rank", "top1", "top5", "candidate_hash", "target_index",
    "sample_id", "entity_id", "policy_name", "raw_content", "transformed_content",
    "request_text", "prompt", "target_injected", "candidate_position",
)


def _text(value: Any) -> str:
    return str(value or "")


def _tokens(value: Any) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+|[^\w\s]", _text(value).lower())


def _ratio(left: float, right: float) -> float:
    return float(left) / float(right) if right else 0.0


def _multiset_preservation(source: str, emitted: str, *, predicate) -> float:
    source_values = Counter(character.lower() for character in source if predicate(character))
    emitted_values = Counter(character.lower() for character in emitted if predicate(character))
    total = sum(source_values.values())
    return sum(min(count, emitted_values[key]) for key, count in source_values.items()) / total if total else 0.0


def _prefix_ratio(source: str, other: str) -> float:
    count = 0
    for left, right in zip(source.lower(), other.lower()):
        if left != right:
            break
        count += 1
    return _ratio(count, len(source))


def _suffix_ratio(source: str, other: str) -> float:
    return _prefix_ratio(source[::-1], other[::-1])


def _token_overlap(left: str, right: str) -> float:
    left_tokens, right_tokens = set(_tokens(left)), set(_tokens(right))
    return _ratio(len(left_tokens & right_tokens), len(left_tokens))


def _char_overlap(left: str, right: str) -> float:
    left_values, right_values = Counter(left.lower()), Counter(right.lower())
    return _ratio(sum(min(value, right_values[key]) for key, value in left_values.items()), len(left))


def _manifest_record(records: list[dict[str, Any]], unit_id: str, mention_id: str) -> dict[str, Any]:
    return next((
        dict(record) for record in records
        if str(record.get("mention_id") or record.get("unit_id") or "") in {mention_id, unit_id}
    ), {})


def _unit_id(unit: dict[str, Any]) -> str:
    return str(unit.get("unit_id") or unit.get("id") or unit.get("uid") or "")


def _feature_context(
    *,
    dataset: str,
    task: dict[str, Any],
    source_unit: dict[str, Any],
    allocated_unit: dict[str, Any],
    minimal_cloud_request: str | None,
    emission_manifest: list[dict[str, Any]],
    all_source_units: list[dict[str, Any]],
    all_allocated_units: list[dict[str, Any]],
    direct_visibility: float | None,
    direct_visibility_metadata: dict[str, Any] | None,
    candidate_universe: dict[str, Any] | None,
    attacker_profile_id: str,
) -> dict[str, Any]:
    unit_id = _unit_id(allocated_unit) or _unit_id(source_unit)
    mention_id = str(allocated_unit.get("mention_id") or source_unit.get("mention_id") or unit_id)
    raw = _text(source_unit.get("raw_content", allocated_unit.get("raw_content")))
    transformed = _text(allocated_unit.get("transformed_content"))
    request = _text(minimal_cloud_request)
    category = normalize_semantic_category(
        source_unit.get("semantic_category", allocated_unit.get("semantic_category", "unknown")), text=raw,
    )
    action = normalize_action(allocated_unit.get("action", "local"))
    metadata = allocated_unit.get("metadata") if isinstance(allocated_unit.get("metadata"), dict) else {}
    transform = metadata.get("transform") if isinstance(metadata.get("transform"), dict) else metadata
    strategy = str(transform.get("strategy") or "unknown")
    manifest = _manifest_record(emission_manifest, unit_id, mention_id)
    if direct_visibility is None or direct_visibility_metadata is None:
        direct_visibility, direct_visibility_metadata = estimate_direct_visibility(
            source_unit, allocated_unit, cloud_request_text=request,
        )
    entity_group = str(allocated_unit.get("entity_group_id") or source_unit.get("entity_group_id") or unit_id)
    entity_mentions = [
        unit for unit in all_allocated_units
        if str(unit.get("entity_group_id") or _unit_id(unit)) == entity_group
    ]
    other_entity_mentions = [unit for unit in entity_mentions if _unit_id(unit) != unit_id]
    same_entity_visible = any(
        parse_bool(unit.get("visible_to_cloud"), default=normalize_action(unit.get("action")) != "local")
        and _contains_complete_value(request, _text(unit.get("raw_content") or unit.get("transformed_content")))
        for unit in other_entity_mentions
    )
    action_counts = Counter(normalize_action(unit.get("action", "local")) for unit in all_allocated_units)
    visible_units = [
        unit for unit in all_allocated_units
        if parse_bool(unit.get("visible_to_cloud"), default=normalize_action(unit.get("action")) != "local")
    ]
    entity_counts = Counter(str(unit.get("entity_group_id") or _unit_id(unit)) for unit in all_allocated_units)
    universe = lookup_candidate_universe(
        candidate_universe, dataset=dataset, category=category, attacker_profile_id=attacker_profile_id,
    )
    source_span = manifest.get("request_span")
    span_length = (
        max(0, int(source_span[1]) - int(source_span[0]))
        if isinstance(source_span, (list, tuple)) and len(source_span) == 2 else 0
    )
    exact_emitted = bool(
        raw and transformed and raw.strip() == transformed.strip()
        and parse_bool(allocated_unit.get("visible_to_cloud"), default=False)
    )
    boundary = direct_visibility_metadata or {}
    warnings = boundary.get("warnings") if isinstance(boundary.get("warnings"), list) else []
    suppressed = bool(manifest.get("suppressed_by_unit_id"))
    emitted_via_parent = str(manifest.get("origin") or "") == "parent" or bool(manifest.get("merged_into_unit_id"))
    raw_tokens, transformed_tokens, request_tokens = _tokens(raw), _tokens(transformed), _tokens(request)
    return {
        "dataset": dataset,
        "domain": str(task.get("domain") or task.get("task_type") or "unknown"),
        "semantic_category": category,
        "attacker_profile_id": attacker_profile_id,
        "candidate_support_bucket": universe.get("support_bucket", "unavailable"),
        "configured_candidate_count": universe.get("configured_candidate_count"),
        "effective_candidate_count": universe.get("effective_candidate_count"),
        "available_decoy_count": universe.get("available_decoy_count"),
        "raw_char_length": len(raw),
        "raw_token_length": len(raw_tokens),
        "raw_contains_digit": any(character.isdigit() for character in raw),
        "raw_contains_letters": any(character.isalpha() for character in raw),
        "raw_contains_punctuation": any(character in string.punctuation for character in raw),
        "raw_numeric_type": bool(raw.strip() and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", raw.strip())),
        "raw_identifier_like": bool(re.search(r"\d", raw) and re.search(r"[A-Za-z]", raw)),
        "action": action,
        "transform_strategy": strategy,
        "emission_status": str(manifest.get("emission_status") or ("local_hidden" if action == "local" else "unknown")),
        "visible_to_cloud": parse_bool(allocated_unit.get("visible_to_cloud"), default=action != "local"),
        "transformed_value_exists": bool(transformed),
        "current_mention_exact_emitted": exact_emitted,
        "current_mention_emitted_span_length": span_length,
        "transformed_char_length": len(transformed),
        "transformed_token_length": len(transformed_tokens),
        "raw_transformed_length_ratio": _ratio(len(transformed), len(raw)),
        "char_overlap_ratio": _char_overlap(raw, transformed),
        "token_overlap_ratio": _token_overlap(raw, transformed),
        "normalized_edit_similarity": SequenceMatcher(None, raw.lower(), transformed.lower()).ratio() if raw else 0.0,
        "raw_substring_in_transformed": bool(raw and raw.lower() in transformed.lower()),
        "transformed_substring_in_raw": bool(transformed and transformed.lower() in raw.lower()),
        "prefix_preservation_ratio": _prefix_ratio(raw, transformed),
        "suffix_preservation_ratio": _suffix_ratio(raw, transformed),
        "digit_preservation_ratio": _multiset_preservation(raw, transformed, predicate=str.isdigit),
        "alphabetic_preservation_ratio": _multiset_preservation(raw, transformed, predicate=str.isalpha),
        "mask_character_count": sum(character in "*#Xx_" for character in transformed),
        "placeholder_flag": bool(re.search(r"\b(?:redacted|hidden|unknown|placeholder)\b|\[[^]]+\]", transformed, re.I)),
        "bucket_strategy_flag": "bucket" in strategy.lower(),
        "generalization_flag": any(token in strategy.lower() for token in ("general", "abstract")),
        "canonicalization_flag": "canonical" in strategy.lower(),
        "exact_preserving_metadata": bool(transform.get("preserves_exact_value")),
        "request_boundary_match_type": str(boundary.get("reason") or "unknown"),
        "direct_visibility_score": float(direct_visibility or 0.0),
        "raw_in_actual_request": bool(raw and _contains_complete_value(request, raw)),
        "partial_raw_coverage": float(boundary.get("partial_coverage") or 0.0),
        "same_entity_visible_elsewhere": same_entity_visible,
        "entity_mention_count": len(entity_mentions),
        "visible_entity_mention_count": sum(normalize_action(unit.get("action")) != "local" for unit in entity_mentions),
        "local_entity_mention_count": sum(normalize_action(unit.get("action")) == "local" for unit in entity_mentions),
        "visible_parent_flag": bool(manifest.get("merged_into_unit_id") and not suppressed),
        "visible_child_count": sum(str(record.get("merged_into_unit_id") or "") == unit_id for record in emission_manifest),
        "overlap_suppression_status": suppressed,
        "emitted_via_parent_flag": emitted_via_parent,
        "actual_request_char_length": len(request),
        "actual_request_token_length": len(request_tokens),
        "visible_iu_count": len(visible_units),
        "disclosed_iu_count": action_counts.get("disclose", 0),
        "abstracted_iu_count": action_counts.get("abstract", 0),
        "obfuscated_iu_count": action_counts.get("obfuscate", 0),
        "local_iu_count": action_counts.get("local", 0),
        "same_category_visible_iu_count": sum(
            normalize_semantic_category(unit.get("semantic_category", "unknown")) == category
            for unit in visible_units
        ),
        "total_entity_count": len(entity_counts),
        "repeated_entity_count": sum(count > 1 for count in entity_counts.values()),
        "raw_request_lexical_overlap_ratio": _token_overlap(raw, request),
        "transformed_request_overlap_ratio": _token_overlap(transformed, request),
        "prefix_request_coverage": _prefix_ratio(raw, request),
        "suffix_request_coverage": _suffix_ratio(raw, request),
        "numeric_request_coverage": _multiset_preservation(raw, request, predicate=str.isdigit),
        "request_category_clue_count": sum(
            normalize_semantic_category(unit.get("semantic_category", "unknown")) == category
            for unit in visible_units
        ),
        "generic_collision_flag": int(manifest.get("request_occurrence_count") or 0) > 1,
        "boundary_warning_count": len(warnings),
        "final_observation_available": minimal_cloud_request is not None,
    }


def _channels(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "prior_features": {name: context.get(name) for name in PRIOR_FEATURES},
        "target_features": {name: context.get(name) for name in TARGET_FEATURES},
        "observation_features": (
            {name: context.get(name) for name in OBSERVATION_FEATURES}
            if context.get("final_observation_available") else None
        ),
        "deterministic_evidence": {
            "target_exact_emitted": bool(context.get("current_mention_exact_emitted")),
            "raw_in_actual_request": bool(context.get("raw_in_actual_request")),
            "same_entity_visible_elsewhere": bool(context.get("same_entity_visible_elsewhere")),
            "final_observation_available": bool(context.get("final_observation_available")),
        },
    }


def extract_recoverability_features_from_runtime(
    *,
    task: dict[str, Any],
    source_unit: dict[str, Any],
    allocated_unit: dict[str, Any],
    minimal_cloud_request: str | None,
    emission_manifest: list[dict[str, Any]] | None,
    all_source_units: list[dict[str, Any]],
    all_allocated_units: list[dict[str, Any]],
    candidate_universe: dict[str, Any] | None,
    attacker_profile_id: str,
    dataset: str | None = None,
    direct_visibility: float | None = None,
    direct_visibility_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_dataset = str(dataset or task.get("dataset") or task.get("metadata", {}).get("dataset") or "unknown").lower()
    context = _feature_context(
        dataset=resolved_dataset, task=task, source_unit=source_unit, allocated_unit=allocated_unit,
        minimal_cloud_request=minimal_cloud_request, emission_manifest=emission_manifest or [],
        all_source_units=all_source_units, all_allocated_units=all_allocated_units,
        direct_visibility=direct_visibility, direct_visibility_metadata=direct_visibility_metadata,
        candidate_universe=candidate_universe, attacker_profile_id=attacker_profile_id,
    )
    return _channels(context)


def extract_recoverability_features_from_audit_row(
    source_row: dict[str, Any],
    audit_row: dict[str, Any],
    *,
    unit_id: str,
    candidate_universe: dict[str, Any] | None,
    attacker_profile_id: str,
) -> dict[str, Any]:
    allocated_units = (source_row.get("allocation_policy") or {}).get("allocated_units") or []
    allocated = next((unit for unit in allocated_units if _unit_id(unit) == str(unit_id)), None)
    source_units = source_row.get("information_units") or source_row.get("parser_information_units") or []
    source = next((unit for unit in source_units if _unit_id(unit) == str(unit_id)), None)
    if allocated is None:
        raise ValueError(f"Allocated unit {unit_id!r} is missing from source policy row")
    source = source or allocated
    audit_unit = next((
        unit for unit in ((audit_row.get("audit_tie") or {}).get("unit_exposures") or [])
        if str(unit.get("unit_id")) == str(unit_id)
    ), {})
    direct_metadata = (audit_unit.get("metadata") or {}).get("direct_visibility")
    return extract_recoverability_features_from_runtime(
        task=source_row.get("task") or {}, source_unit=source, allocated_unit=allocated,
        minimal_cloud_request=source_row.get("minimal_cloud_request"),
        emission_manifest=source_row.get("request_emission_manifest") or [],
        all_source_units=source_units, all_allocated_units=allocated_units,
        candidate_universe=candidate_universe, attacker_profile_id=attacker_profile_id,
        dataset=source_row.get("dataset") or infer_dataset(source_row),
        direct_visibility=audit_unit.get("direct_visibility"), direct_visibility_metadata=direct_metadata,
    )


def feature_schema_artifact() -> dict[str, Any]:
    artifact = {
        "version": FEATURE_SCHEMA_VERSION,
        "channel_features": {
            "prior": list(PRIOR_FEATURES),
            "target": list(TARGET_FEATURES),
            "observation": list(OBSERVATION_FEATURES),
        },
        "categorical_features": sorted(set(PRIOR_CATEGORICAL + TARGET_CATEGORICAL_EXTRA + OBSERVATION_CATEGORICAL_EXTRA)),
        "numeric_features": sorted(set(PRIOR_NUMERIC + TARGET_NUMERIC_EXTRA + OBSERVATION_NUMERIC_EXTRA)),
        "boolean_features": sorted(set(PRIOR_BOOLEAN + TARGET_BOOLEAN_EXTRA + OBSERVATION_BOOLEAN_EXTRA)),
        "missing_value_rules": {
            "categorical": "most_frequent_then_unknown",
            "numeric": "median",
            "boolean": "most_frequent_then_zero_one",
            "observation_without_final_request": "channel_unavailable",
        },
        "allowed_values": {
            "action": ["local", "abstract", "obfuscate", "disclose", "unknown"],
            "dataset": ["medqa", "casehold", "sharegpt", "wildchat"],
        },
        "forbidden_feature_tokens": list(FORBIDDEN_MODEL_FEATURE_TOKENS),
        "contains_raw_text": False,
        "contains_policy_name": False,
    }
    artifact["schema_hash"] = stable_hash(artifact)
    return artifact


def validate_feature_columns(feature_names: list[str] | tuple[str, ...]) -> list[str]:
    return [
        name for name in feature_names
        if any(token in str(name).lower() for token in FORBIDDEN_MODEL_FEATURE_TOKENS)
    ]
