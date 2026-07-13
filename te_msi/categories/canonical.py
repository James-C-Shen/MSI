"""Single canonical semantic-category normalization layer.

Only English labels are normalized here. Provider-specific parsers may emit
their native labels, but every Information Unit crosses this boundary before
dependency, allocation, transformation, or exposure logic consumes it.
"""

from __future__ import annotations

import copy
from collections import Counter
from enum import Enum
import re
from typing import Any, Iterable, Mapping
import warnings


NORMALIZER_VERSION = "category_normalizer_v1"


# This set intentionally includes every category currently used by parser,
# policy, transform, dependency, privacy, exposure, audit, and dataset code.
CANONICAL_CATEGORIES = frozenset(
    {
        # Identity and location.
        "person_name",
        "phone_number",
        "email_address",
        "id_doc",
        "account_number",
        "address",
        "location",
        "hospital",
        "organization",
        "affiliation",
        "occupation",
        "username",
        "marital_status",
        "race",
        "ethnicity",
        "educational_record",
        "url",
        # Demographics and time.
        "age",
        "gender",
        "date",
        "travel_date",
        "duration",
        "departure_time",
        # Medical.
        "symptom",
        "diagnosis",
        "suspected_diagnosis",
        "medical_history",
        "negated_medical_history",
        "family_history",
        "medication",
        "allergy",
        "lab_result",
        "vital_sign",
        "imaging",
        "procedure",
        "severity",
        "pregnancy",
        "lifestyle",
        "exposure",
        "negation",
        # Travel.
        "destination",
        "companion",
        "budget",
        "budget_level",
        "hotel_preference",
        "hotel_feature",
        "hotel_stars",
        "hotel_location_constraint",
        "transport_need",
        "accessibility_need",
        "travel_preference",
        "health_constraint",
        "attraction_preference",
        "cuisine",
        "cuisine_preference",
        "restaurant_requirement",
        "route_origin",
        "route_destination",
        "city",
        "taxi_destination",
        "day_trip_destination",
        "address_city",
        "avoidance_constraint",
        "special_request",
        "ticket_class",
        "health_cond",
        "health_negation",
        "travelling_with_baby",
        # Task and generic document structure.
        "task_goal",
        "prompt_context",
        "baseline_entity",
        "holding_slot",
        "target_slot",
        "preference",
        "constraint",
        "reasoning_evidence",
        # Legal.
        "legal_party",
        "legal_event",
        "contract",
        "case_citation",
        "statute_citation",
        "section_reference",
        "legal_issue",
        "fact_pattern",
        "procedural_history",
        "party_argument",
        "legal_rule",
        "statutory_provision",
        "statutory_definition",
        "precedent_holding",
        "legal_reasoning",
        "court_conclusion",
        "background",
        # Finance and consumer domains.
        "income",
        "debt",
        "asset",
        "investment_goal",
        "risk_preference",
        "financial_status",
        "consumer_product",
        "consumer_complaint",
        # Fallback.
        "unknown",
    }
)


CATEGORY_ALIASES: dict[str, str] = {
    # Identity.
    "person": "person_name",
    "name": "person_name",
    "full_name": "person_name",
    "patient_name": "person_name",
    "per": "person_name",
    "phone": "phone_number",
    "telephone": "phone_number",
    "mobile": "phone_number",
    "email": "email_address",
    "mail_address": "email_address",
    "passport": "id_doc",
    "passport_number": "id_doc",
    "identity_document": "id_doc",
    "id_document": "id_doc",
    "id_number": "id_doc",
    "national_id": "id_doc",
    "identifier": "id_doc",
    "id": "id_doc",
    "account": "account_number",
    "bank_account": "account_number",
    "credit_card": "account_number",
    "gpe": "location",
    "loc": "location",
    "place": "location",
    "geo": "location",
    "geolocation": "location",
    "org": "organization",
    "medical_institution": "hospital",
    "healthcare_institution": "hospital",
    "clinic": "hospital",
    # Demographics and time.
    "sex": "gender",
    "biological_sex": "gender",
    "patient_age": "age",
    "time": "date",
    "visit_date": "date",
    "time_period": "duration",
    "time_course": "duration",
    "symptom_duration": "duration",
    # Medical.
    "disease": "diagnosis",
    "condition": "diagnosis",
    "medical_condition": "diagnosis",
    "confirmed_diagnosis": "diagnosis",
    "suspected_condition": "suspected_diagnosis",
    "differential_diagnosis": "suspected_diagnosis",
    "chief_complaint": "symptom",
    "clinical_symptom": "symptom",
    "complaint": "symptom",
    "sign": "symptom",
    "finding": "symptom",
    "clinical_finding": "symptom",
    "past_history": "medical_history",
    "past_medical_history": "medical_history",
    "history": "medical_history",
    "positive_history": "medical_history",
    "drug": "medication",
    "medicine": "medication",
    "lab": "lab_result",
    "laboratory_result": "lab_result",
    "lab_test": "lab_result",
    "laboratory_test": "lab_result",
    "test_result": "lab_result",
    "lab_indicator": "lab_result",
    "lab_value": "lab_result",
    "vitals": "vital_sign",
    "vital": "vital_sign",
    "vital_signs": "vital_sign",
    "imaging_result": "imaging",
    "radiology": "imaging",
    "severity_level": "severity",
    # Travel.
    "travel_destination": "destination",
    "travel_companion": "companion",
    "companions": "companion",
    "travel_budget": "budget",
    "money": "budget",
    "price": "budget",
    "budget_keyword": "budget",
    "hotel_requirement": "hotel_preference",
    "accommodation": "hotel_preference",
    "stars": "hotel_stars",
    "feature": "hotel_feature",
    "hotel_internet": "hotel_feature",
    "wifi": "hotel_feature",
    "trip_duration": "duration",
    "restaurant_food": "cuisine_preference",
    "food_preference": "cuisine_preference",
    "restaurant_request": "restaurant_requirement",
    "restaurant_area": "restaurant_requirement",
    "restaurant_book_people": "companion",
    "attraction_area": "location",
    "attraction_type": "attraction_preference",
    "hotel_area": "hotel_location_constraint",
    "day": "travel_date",
    "time_expr": "departure_time",
    "taxi_arrive_by": "departure_time",
    "taxi_departure": "route_origin",
    "train_departure": "route_origin",
    "train_destination": "route_destination",
    "accessibility": "accessibility_need",
    "health_condition": "health_cond",
    "specific_time": "departure_time",
    # Task and generic content.
    "task": "task_goal",
    "goal": "task_goal",
    "task_objective": "task_goal",
    "instruction": "task_goal",
    "task_instruction": "task_goal",
    "content": "prompt_context",
    "document_content": "prompt_context",
    "prompt_content": "prompt_context",
    "requirement": "constraint",
    # Baseline labels.
    "medical": "medical_history",
    "health_information": "medical_history",
    "health_info": "medical_history",
}


_CAMEL_BOUNDARY_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_TOKEN_SEPARATORS = re.compile(r"[\s\-/.]+")
_MULTIPLE_UNDERSCORES = re.compile(r"_+")
_HOSPITAL_TERMS = re.compile(
    r"\b(?:hospital|clinic|medical\s+cent(?:er|re)|healthcare\s+cent(?:er|re)|"
    r"medical\s+institution|healthcare\s+institution)\b",
    re.I,
)
_TRAVEL_DATE_TERMS = re.compile(r"\b(?:travel|trip|departure|arrival|itinerary|flight|hotel|check[ -]?in)\b", re.I)


def _enum_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _audit_value(value: Any) -> Any:
    value = _enum_value(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def normalize_category_token(value: Any) -> str:
    """Normalize category spelling and separators without applying aliases."""

    value = _enum_value(value)
    if value is None:
        return "unknown"
    token = str(value).strip()
    if not token:
        return "unknown"
    token = _CAMEL_BOUNDARY_2.sub(r"\1_\2", token)
    token = _CAMEL_BOUNDARY_1.sub(r"\1_\2", token)
    token = _TOKEN_SEPARATORS.sub("_", token.lower())
    token = _MULTIPLE_UNDERSCORES.sub("_", token).strip("_")
    return token or "unknown"


def _domain_disambiguation(token: str, text: str | None, domain: str | None, task_type: str | None) -> str | None:
    content = str(text or "")
    if token == "location" and _HOSPITAL_TERMS.search(content):
        return "hospital"
    is_travel = str(domain or "").lower() == "travel" or str(task_type or "").lower() == "travel_planning"
    if token == "date" and is_travel and (
        str(task_type or "").lower() == "travel_planning" or _TRAVEL_DATE_TERMS.search(content)
    ):
        return "travel_date"
    return None


def normalize_semantic_category(
    category: Any,
    *,
    text: str | None = None,
    domain: str | None = None,
    task_type: str | None = None,
    strict: bool = False,
) -> str:
    """Return the canonical category for an English parser or dataset label."""

    token = normalize_category_token(category)
    disambiguated = _domain_disambiguation(token, text, domain, task_type)
    if disambiguated is not None:
        return disambiguated
    if token in CANONICAL_CATEGORIES:
        return token
    canonical = CATEGORY_ALIASES.get(token)
    if canonical is not None:
        return canonical
    if strict:
        excerpt = str(text or "")[:120]
        raise ValueError(
            "Unknown semantic category: "
            f"raw_category={_audit_value(category)!r}, normalized_token={token!r}, "
            f"raw_content_excerpt={excerpt!r}, domain={domain!r}, task_type={task_type!r}"
        )
    return "unknown"


def is_canonical_category(category: Any) -> bool:
    """Return whether *category* is already an exact canonical token."""

    return isinstance(category, str) and category in CANONICAL_CATEGORIES


def get_supported_categories() -> tuple[str, ...]:
    """Return the stable sorted canonical vocabulary."""

    return tuple(sorted(CANONICAL_CATEGORIES))


def validate_category_aliases(aliases: Mapping[Any, str]) -> None:
    """Validate targets and detect conflicts after token normalization."""

    normalized_targets: dict[str, str] = {}
    for raw_key, target in aliases.items():
        token = normalize_category_token(raw_key)
        if target not in CANONICAL_CATEGORIES:
            raise ValueError(
                f"Alias {raw_key!r} has non-canonical target {target!r}"
            )
        previous = normalized_targets.get(token)
        if previous is not None and previous != target:
            raise ValueError(
                f"Conflicting category aliases normalize to {token!r}: "
                f"{previous!r} != {target!r}"
            )
        if token in CANONICAL_CATEGORIES and token != target:
            raise ValueError(
                f"Alias {raw_key!r} conflicts with canonical category {token!r}"
            )
        normalized_targets[token] = target


def _unit_get(unit: Any, *names: str, default: Any = None) -> Any:
    if isinstance(unit, dict):
        for name in names:
            if name in unit:
                return unit[name]
        return default
    for name in names:
        if hasattr(unit, name):
            return getattr(unit, name)
    return default


def _unit_id(unit: Any) -> str:
    return str(_unit_get(unit, "id", "uid", "unit_id", default="") or "")


def _unit_category_value(unit: Any) -> Any:
    for name in ("semantic_category", "category", "label"):
        value = _unit_get(unit, name, default=None)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def _unit_text(unit: Any) -> str:
    return str(_unit_get(unit, "raw_content", "text", default="") or "")


def _metadata(unit: Any) -> dict[str, Any]:
    current = _unit_get(unit, "metadata", default=None)
    if isinstance(current, dict):
        return current
    metadata: dict[str, Any] = {}
    if isinstance(unit, dict):
        unit["metadata"] = metadata
    else:
        setattr(unit, "metadata", metadata)
    return metadata


def _set_semantic_category(unit: Any, category: str) -> None:
    if isinstance(unit, dict):
        unit["semantic_category"] = category
    elif hasattr(unit, "semantic_category"):
        setattr(unit, "semantic_category", category)
    elif hasattr(unit, "category"):
        setattr(unit, "category", category)
    else:
        raise TypeError(f"Unsupported Information Unit type: {type(unit).__name__}")


def normalize_information_unit_category(
    unit: Any,
    *,
    domain: str | None = None,
    task_type: str | None = None,
    strict: bool = False,
    copy_unit: bool = True,
) -> Any:
    """Normalize one dict or dataclass-like Information Unit, preserving audit metadata."""

    normalized_unit = copy.deepcopy(unit) if copy_unit else unit
    metadata = _metadata(normalized_unit)
    original = metadata.get("original_semantic_category")
    if "original_semantic_category" not in metadata:
        original = _unit_category_value(normalized_unit)
        metadata["original_semantic_category"] = _audit_value(original)
    current = _unit_category_value(normalized_unit)
    token = normalize_category_token(current)
    original_token = normalize_category_token(original)
    try:
        canonical = normalize_semantic_category(
            current,
            text=_unit_text(normalized_unit),
            domain=domain,
            task_type=task_type,
            strict=strict,
        )
    except ValueError as exc:
        raise ValueError(
            f"{exc}; unit_id={_unit_id(normalized_unit)!r}, "
            f"original_category={original!r}"
        ) from exc
    alias_applied = canonical != "unknown" and canonical != original_token
    record = {
        "original": original,
        "normalized_token": original_token,
        "canonical": canonical,
        "alias_applied": alias_applied,
        "unknown": canonical == "unknown",
        "normalizer_version": NORMALIZER_VERSION,
    }
    metadata["category_normalization"] = record
    _set_semantic_category(normalized_unit, canonical)
    if canonical == "unknown" and token != "unknown":
        warnings.warn(
            "Unknown semantic category normalized to 'unknown': "
            f"unit_id={_unit_id(normalized_unit)!r}, raw_category={original!r}, "
            f"normalized_token={token!r}, raw_content_excerpt={_unit_text(normalized_unit)[:120]!r}, "
            f"domain={domain!r}, task_type={task_type!r}",
            RuntimeWarning,
            stacklevel=2,
        )
    return normalized_unit


def normalize_information_units(
    units: Iterable[Any],
    *,
    domain: str | None = None,
    task_type: str | None = None,
    strict: bool = False,
    copy_units: bool = True,
) -> list[Any]:
    """Normalize Information Units without changing order or non-category fields."""

    return [
        normalize_information_unit_category(
            unit,
            domain=domain,
            task_type=task_type,
            strict=strict,
            copy_unit=copy_units,
        )
        for unit in units
    ]


def summarize_category_normalization(
    units: Iterable[Any],
    *,
    max_unknown_examples: int = 20,
    excerpt_length: int = 120,
) -> dict[str, Any]:
    """Build an auditable aggregate summary from normalized Information Units."""

    if max_unknown_examples < 0:
        raise ValueError("max_unknown_examples must be non-negative")
    if excerpt_length < 1:
        raise ValueError("excerpt_length must be positive")
    rows = list(units)
    original_counts: Counter[str] = Counter()
    normalized_token_counts: Counter[str] = Counter()
    canonical_counts: Counter[str] = Counter()
    alias_count = 0
    unknown_count = 0
    unknown_examples: list[dict[str, Any]] = []
    for unit in rows:
        metadata = _unit_get(unit, "metadata", default={})
        record = metadata.get("category_normalization", {}) if isinstance(metadata, dict) else {}
        original = record.get(
            "original",
            _unit_category_value(unit) or "unknown",
        )
        normalized_token = str(
            record.get("normalized_token", normalize_category_token(original))
        )
        canonical = normalize_semantic_category(
            _unit_category_value(unit) or "unknown"
        )
        original_counts[str(original)] += 1
        normalized_token_counts[normalized_token] += 1
        canonical_counts[canonical] += 1
        alias_applied = bool(
            record.get(
                "alias_applied",
                canonical != "unknown" and canonical != normalized_token,
            )
        )
        alias_count += int(alias_applied)
        is_unknown = canonical == "unknown"
        unknown_count += int(is_unknown)
        if is_unknown and len(unknown_examples) < max_unknown_examples:
            unknown_examples.append(
                {
                    "unit_id": _unit_id(unit),
                    "raw_category": _audit_value(original),
                    "normalized_token": normalized_token,
                    "raw_content_excerpt": _unit_text(unit)[:excerpt_length],
                }
            )
    total = len(rows)
    return {
        "normalizer_version": NORMALIZER_VERSION,
        "total_units": total,
        "canonical_count": total - unknown_count,
        "alias_applied_count": alias_count,
        "unknown_count": unknown_count,
        "unknown_rate": unknown_count / total if total else 0.0,
        "original_category_counts": dict(sorted(original_counts.items())),
        "normalized_token_counts": dict(sorted(normalized_token_counts.items())),
        "canonical_category_counts": dict(sorted(canonical_counts.items())),
        "unknown_examples": unknown_examples,
    }


def _validate_category_tables() -> None:
    if "unknown" not in CANONICAL_CATEGORIES:
        raise RuntimeError("CANONICAL_CATEGORIES must contain 'unknown'")
    invalid_targets = set(CATEGORY_ALIASES.values()) - CANONICAL_CATEGORIES
    if invalid_targets:
        raise RuntimeError(
            f"Category aliases have non-canonical targets: {sorted(invalid_targets)}"
        )
    unnormalized_keys = {
        key for key in CATEGORY_ALIASES if normalize_category_token(key) != key
    }
    if unnormalized_keys:
        raise RuntimeError(
            f"Category alias keys must be normalized tokens: {sorted(unnormalized_keys)}"
        )
    conflicting_canonical_keys = {
        key: target
        for key, target in CATEGORY_ALIASES.items()
        if key in CANONICAL_CATEGORIES and key != target
    }
    if conflicting_canonical_keys:
        raise RuntimeError(
            "Category aliases conflict with canonical categories: "
            f"{conflicting_canonical_keys}"
        )
    validate_category_aliases(CATEGORY_ALIASES)


_validate_category_tables()
