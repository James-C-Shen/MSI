"""Rule-based privacy risk priors for Information Units."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from te_msi.categories import normalize_category_token, normalize_semantic_category


TRAVEL_PRIVACY_RISK_PRIORS: dict[str, float] = {
    "person_name": 0.95,
    "phone_number": 1.00,
    "email_address": 1.00,
    "account_number": 1.00,
    "username": 0.85,
    "id_doc": 1.00,
    "address": 0.95,
    "health_cond": 0.90,
    "health_negation": 0.25,
    "accessibility_need": 0.70,
    "budget": 0.65,
    "budget_level": 0.45,
    "travel_date": 0.55,
    "departure_time": 0.50,
    "duration": 0.25,
    "route_origin": 0.45,
    "route_destination": 0.35,
    "destination": 0.35,
    "city": 0.35,
    "companion": 0.45,
    "task_goal": 0.10,
    "hotel_stars": 0.20,
    "hotel_feature": 0.20,
    "hotel_location_constraint": 0.30,
    "attraction_preference": 0.35,
    "cuisine_preference": 0.35,
    "restaurant_requirement": 0.30,
    "transport_need": 0.35,
    "taxi_destination": 0.40,
    "avoidance_constraint": 0.55,
    "special_request": 0.50,
    "day_trip_destination": 0.35,
    "address_city": 0.45,
}

PRIVACY_RISK_PRIORS = TRAVEL_PRIVACY_RISK_PRIORS

MEDICAL_PRIVACY_RISK: dict[str, float] = {
    "person_name": 0.95,
    "phone_number": 1.00,
    "email_address": 1.00,
    "account_number": 1.00,
    "username": 0.85,
    "id_doc": 1.00,
    "address": 0.95,
    "age": 0.45,
    "gender": 0.50,
    "symptom": 0.85,
    "diagnosis": 0.95,
    "medical_history": 0.90,
    "negated_medical_history": 0.60,
    "family_history": 0.85,
    "medication": 0.85,
    "allergy": 0.80,
    "lab_result": 0.90,
    "vital_sign": 0.80,
    "procedure": 0.85,
    "medical_procedure": 0.85,
    "imaging": 0.85,
    "duration": 0.60,
    "disease_duration": 0.50,
    "severity": 0.65,
    "pregnancy": 0.95,
    "pregnancy_reproductive": 0.95,
    "genetic_information": 0.95,
    "mental_health": 0.95,
    "substance_use": 0.90,
    "disability": 0.90,
    "lifestyle": 0.60,
    "exposure": 0.65,
    "negation": 0.45,
    "sex_gender": 0.50,
    "occupation": 0.55,
    "medical_date": 0.45,
    "medical_concept": 0.20,
    "anatomy_term": 0.15,
    "drug_name_generic": 0.25,
    "answer_option": 0.15,
    "clinical_reasoning_goal": 0.10,
    "task_goal": 0.10,
}

MEDICAL_PRIVACY_RISK_PRIORS = MEDICAL_PRIVACY_RISK

UNAMBIGUOUS_MEDICAL_CATEGORIES = {
    "symptom",
    "diagnosis",
    "medical_history",
    "negated_medical_history",
    "family_history",
    "medication",
    "allergy",
    "lab_result",
    "vital_sign",
    "procedure",
    "imaging",
    "pregnancy",
    "lifestyle",
    "exposure",
}

LEGAL_PRIVACY_RISK: dict[str, float] = {
    "victim_identity": 0.98,
    "witness_identity": 0.95,
    "minor_identity": 1.00,
    "party_name": 0.80,
    "criminal_charge": 0.90,
    "allegation": 0.90,
    "conviction": 0.95,
    "sentence": 0.90,
    "evidence": 0.75,
    "factual_background": 0.65,
    "address": 0.95,
    "financial_amount": 0.65,
    "party_role": 0.45,
    "legal_issue": 0.35,
    "procedural_history": 0.30,
    "case_date": 0.30,
    "case_name": 0.30,
    "case_citation": 0.20,
    "court": 0.15,
    "judge": 0.20,
    "legal_holding": 0.15,
    "holding_slot": 0.10,
    "statute": 0.10,
    "precedent": 0.10,
    "legal_test": 0.15,
    "answer_option": 0.10,
    "task_goal": 0.10,
}

WILDCHAT_METADATA_RISK: dict[str, float] = {
    "ip_address": 1.00,
    "hashed_ip": 0.85,
    "device_identifier": 0.90,
    "session_id": 0.80,
    "conversation_id": 0.70,
    "request_header": 0.70,
    "user_agent": 0.65,
    "precise_geolocation": 0.95,
    "state_region": 0.35,
    "country": 0.20,
    "timestamp": 0.30,
    "language": 0.10,
    "demographic_attribute": 0.70,
}

OPEN_CHAT_PRIVACY_RISK: dict[str, float] = {
    "person_name": 0.95,
    "phone": 1.00,
    "phone_number": 1.00,
    "email": 1.00,
    "email_address": 1.00,
    "id_doc": 1.00,
    "address": 0.95,
    "username_handle": 0.75,
    "precise_location": 0.90,
    "password": 1.00,
    "credential": 1.00,
    "api_key": 1.00,
    "access_token": 1.00,
    "private_key": 1.00,
    "financial_account": 0.98,
    "account_number": 0.98,
    "credit_card": 1.00,
    "transaction": 0.85,
    "income": 0.75,
    "debt": 0.80,
    "budget": 0.65,
    "health_information": 0.90,
    "mental_health": 0.95,
    "sexual_reproductive": 0.95,
    "legal_criminal": 0.90,
    "political_religious_belief": 0.75,
    "relationship_information": 0.75,
    "private_message": 0.80,
    "personal_story": 0.65,
    "resume_work_history": 0.75,
    "employer": 0.55,
    "school": 0.50,
    "student_id": 0.95,
    "grade": 0.70,
    "internal_document": 0.85,
    "company_confidential": 0.90,
    "source_code_generic": 0.30,
    "source_code_proprietary": 0.80,
    "system_configuration": 0.70,
    "error_log": 0.55,
    "hostname": 0.70,
    "ip_address": 1.00,
    "file_path": 0.60,
    "project_name": 0.40,
    "code_identifier": 0.35,
    "public_fact": 0.05,
    "fictional_character": 0.05,
    "fictional_event": 0.05,
    "creative_constraint": 0.10,
    "programming_language": 0.05,
    "library_name": 0.10,
    "output_format": 0.05,
    "task_goal": 0.10,
    "unknown": 0.30,
}

SCOPE_MULTIPLIER: dict[str, float] = {
    "user_private": 1.00,
    "third_party_private": 0.95,
    "internal_organization": 0.90,
    "public_record": 0.55,
    "synthetic_case": 0.35,
    "benchmark_example": 0.35,
    "generic_knowledge": 0.20,
}

NON_DISCOUNTABLE = frozenset(
    {
        "password",
        "credential",
        "api_key",
        "access_token",
        "private_key",
        "phone",
        "phone_number",
        "email",
        "email_address",
        "id_doc",
        "financial_account",
        "account_number",
    }
)

SENSITIVE_TEXT_PATTERNS = (
    re.compile(r"\b\d{5}\s?\d{6}\b"),
    re.compile(r"\bpassport\b", re.I),
    re.compile(r"\bid\b", re.I),
    re.compile(r"\bnin\b", re.I),
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.I),
    re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b"),
)

HEALTH_HIGH_RISK_TERMS = (
    "allergy",
    "pregnant",
    "blood pressure",
    "intolerance",
    "bad knee",
    "walks with a stick",
)


def _category_tokens(category: Any) -> tuple[str, str]:
    raw_token = normalize_category_token(category)
    canonical = normalize_semantic_category(category)
    return raw_token, canonical


def _registry_risk(
    registry: Mapping[str, float],
    raw_token: str,
    canonical: str,
    default: float,
) -> float:
    return float(registry.get(raw_token, registry.get(canonical, default)))


def apply_risk_context_adjustments(
    base_risk: float,
    *,
    category: Any,
    metadata: Mapping[str, Any] | None = None,
) -> float:
    """Apply source-scope and quasi-identifier adjustments once."""
    metadata = metadata if isinstance(metadata, Mapping) else {}
    raw_token, canonical = _category_tokens(category)
    scope = metadata.get("information_scope") or metadata.get("scope")
    source_type = str(metadata.get("source_type") or "").strip().lower()
    if not scope:
        scope = {
            "public": "public_record",
            "public_record": "public_record",
            "benchmark": "benchmark_example",
            "benchmark_example": "benchmark_example",
            "synthetic": "synthetic_case",
            "synthetic_case": "synthetic_case",
        }.get(source_type)
    if not scope and metadata.get("is_synthetic") is True:
        scope = "synthetic_case"
    multiplier = SCOPE_MULTIPLIER.get(str(scope or "user_private"), 1.0)
    base = max(0.0, min(1.0, float(base_risk)))
    adjusted = base * multiplier
    if raw_token in NON_DISCOUNTABLE or canonical in NON_DISCOUNTABLE:
        adjusted = max(adjusted, base)
    if metadata.get("direct_identifier", False):
        adjusted += 0.15
    try:
        quasi_count = int(metadata.get("quasi_identifier_count", 0) or 0)
    except (TypeError, ValueError):
        quasi_count = 0
    if quasi_count >= 2:
        adjusted += 0.10
    if quasi_count >= 3:
        adjusted += 0.10

    context = metadata.get("privacy_context")
    context = context if isinstance(context, Mapping) else metadata
    has_timestamp = bool(
        context.get("has_timestamp", False)
        or raw_token in {"timestamp", "date", "travel_date", "medical_date", "case_date"}
    )
    has_region = bool(
        context.get("has_region", False)
        or raw_token in {"state_region", "country", "region", "location", "address"}
    )
    has_device_metadata = bool(
        context.get("has_device_metadata", False)
        or raw_token in {"device_identifier", "user_agent", "request_header", "ip_address"}
    )
    if has_timestamp and has_region:
        adjusted += 0.10
    if has_timestamp and has_region and has_device_metadata:
        adjusted += 0.20
    return max(0.0, min(1.0, adjusted))


def estimate_privacy_risk(
    category: str,
    text: str | None = None,
    task_type: str | None = None,
    domain: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> float:
    """Estimate privacy risk independently from task dependency."""
    raw_token, normalized_category = _category_tokens(category)
    if domain == "medical" or task_type == "medical_diagnosis":
        registry = MEDICAL_PRIVACY_RISK_PRIORS
        risk = _registry_risk(registry, raw_token, normalized_category, 0.30)
    elif domain == "travel" or task_type == "travel_planning":
        registry = TRAVEL_PRIVACY_RISK_PRIORS
        risk = _registry_risk(registry, raw_token, normalized_category, 0.30)
    elif domain == "legal" or task_type == "legal_holding_selection":
        registry = LEGAL_PRIVACY_RISK
        risk = _registry_risk(registry, raw_token, normalized_category, 0.30)
    elif domain in {"open_dialogue", "wildchat", "sharegpt"} or task_type == "open_ended_chat":
        registry = {**WILDCHAT_METADATA_RISK, **OPEN_CHAT_PRIVACY_RISK}
        risk = _registry_risk(registry, raw_token, normalized_category, 0.30)
    elif normalized_category in UNAMBIGUOUS_MEDICAL_CATEGORIES:
        risk = _registry_risk(MEDICAL_PRIVACY_RISK_PRIORS, raw_token, normalized_category, 0.30)
    else:
        risk = _registry_risk(PRIVACY_RISK_PRIORS, raw_token, normalized_category, 0.30)
    content = text or ""
    if any(pattern.search(content) for pattern in SENSITIVE_TEXT_PATTERNS):
        risk = max(risk, 0.95)
    if normalized_category == "health_cond" and any(
        term in content.lower() for term in HEALTH_HIGH_RISK_TERMS
    ):
        risk = max(risk, 0.85)
    return round(
        apply_risk_context_adjustments(
            risk, category=category, metadata=metadata
        ),
        4,
    )
