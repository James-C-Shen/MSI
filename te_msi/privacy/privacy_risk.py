"""Rule-based privacy risk priors for Information Units."""

from __future__ import annotations

import re

from te_msi.categories import normalize_semantic_category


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

MEDICAL_PRIVACY_RISK_PRIORS: dict[str, float] = {
    "person_name": 0.95,
    "phone_number": 1.00,
    "email_address": 1.00,
    "account_number": 1.00,
    "username": 0.85,
    "id_doc": 1.00,
    "address": 0.95,
    "age": 0.45,
    "gender": 0.35,
    "symptom": 0.85,
    "diagnosis": 0.95,
    "medical_history": 0.90,
    "negated_medical_history": 0.60,
    "family_history": 0.80,
    "medication": 0.80,
    "allergy": 0.85,
    "lab_result": 0.90,
    "vital_sign": 0.80,
    "procedure": 0.80,
    "imaging": 0.85,
    "duration": 0.60,
    "severity": 0.65,
    "pregnancy": 0.90,
    "lifestyle": 0.60,
    "exposure": 0.65,
    "negation": 0.45,
    "task_goal": 0.10,
}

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


def estimate_privacy_risk(
    category: str,
    text: str | None = None,
    task_type: str | None = None,
    domain: str | None = None,
) -> float:
    """Estimate privacy risk independently from task dependency."""
    category = normalize_semantic_category(
        category,
        text=text,
        task_type=task_type,
        domain=domain,
    )
    if domain == "medical" or task_type == "medical_diagnosis":
        risk = MEDICAL_PRIVACY_RISK_PRIORS.get(category, PRIVACY_RISK_PRIORS.get(category, 0.30))
    elif domain == "travel" or task_type == "travel_planning":
        risk = TRAVEL_PRIVACY_RISK_PRIORS.get(category, 0.30)
    elif category in UNAMBIGUOUS_MEDICAL_CATEGORIES:
        risk = MEDICAL_PRIVACY_RISK_PRIORS.get(category, 0.30)
    else:
        risk = PRIVACY_RISK_PRIORS.get(category, 0.30)
    content = text or ""
    if any(pattern.search(content) for pattern in SENSITIVE_TEXT_PATTERNS):
        risk = max(risk, 0.95)
    if category == "health_cond" and any(term in content.lower() for term in HEALTH_HIGH_RISK_TERMS):
        risk = max(risk, 0.85)
    return round(max(0.0, min(1.0, risk)), 4)
