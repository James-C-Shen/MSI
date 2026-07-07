"""Rule-based privacy risk priors for Information Units."""

from __future__ import annotations

import re


PRIVACY_RISK_PRIORS: dict[str, float] = {
    "person_name": 0.95,
    "phone": 1.00,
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
    "companions": 0.45,
    "task_goal": 0.10,
    "hotel_stars": 0.20,
    "hotel_feature": 0.20,
    "hotel_location_constraint": 0.30,
    "attraction_preference": 0.35,
    "cuisine_preference": 0.35,
    "restaurant_request": 0.30,
    "transport_need": 0.35,
    "taxi_destination": 0.40,
    "avoidance_constraint": 0.55,
    "special_request": 0.50,
    "day_trip_destination": 0.35,
    "address_city": 0.45,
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


def estimate_privacy_risk(category: str, text: str | None = None) -> float:
    """Estimate privacy risk independently from task dependency."""
    risk = PRIVACY_RISK_PRIORS.get(category, 0.30)
    content = text or ""
    if any(pattern.search(content) for pattern in SENSITIVE_TEXT_PATTERNS):
        risk = max(risk, 0.95)
    if category == "health_cond" and any(term in content.lower() for term in HEALTH_HIGH_RISK_TERMS):
        risk = max(risk, 0.85)
    return round(max(0.0, min(1.0, risk)), 4)

