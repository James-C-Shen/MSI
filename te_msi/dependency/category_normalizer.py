"""Normalize parser-specific IU categories into schema-level categories."""

from __future__ import annotations


TRAVEL_CATEGORY_NORMALIZATION_MAP: dict[str, str] = {
    "stars": "hotel_stars",
    "feature": "hotel_feature",
    "hotel_internet": "hotel_feature",
    "trip_duration": "duration",
    "date": "travel_date",
    "price": "budget",
    "restaurant_food": "cuisine_preference",
    "food_preference": "cuisine_preference",
    "budget_keyword": "budget",
    "specific_time": "departure_time",
}

CATEGORY_NORMALIZATION_MAP = TRAVEL_CATEGORY_NORMALIZATION_MAP

MEDICAL_CATEGORY_NORMALIZATION_MAP: dict[str, str] = {
    "sex": "gender",
    "patient_age": "age",
    "chief_complaint": "symptom",
    "complaint": "symptom",
    "sign": "symptom",
    "finding": "symptom",
    "clinical_finding": "symptom",
    "disease": "diagnosis",
    "condition": "diagnosis",
    "past_history": "medical_history",
    "history": "medical_history",
    "family_history": "family_history",
    "drug": "medication",
    "medicine": "medication",
    "lab": "lab_result",
    "lab_test": "lab_result",
    "laboratory_result": "lab_result",
    "vitals": "vital_sign",
    "vital": "vital_sign",
    "imaging_result": "imaging",
    "radiology": "imaging",
    "time_course": "duration",
    "symptom_duration": "duration",
    "severity_level": "severity",
}

def normalize_iu_category(
    category: str,
    text: str | None = None,
    task_type: str | None = None,
    domain: str | None = None,
) -> str:
    """Return the schema-level category name for a parser category."""
    del text
    if domain == "medical" or task_type == "medical_diagnosis":
        return MEDICAL_CATEGORY_NORMALIZATION_MAP.get(category, category)
    if domain == "travel" or task_type == "travel_planning":
        return TRAVEL_CATEGORY_NORMALIZATION_MAP.get(category, category)
    if category in MEDICAL_CATEGORY_NORMALIZATION_MAP and category not in CATEGORY_NORMALIZATION_MAP:
        return MEDICAL_CATEGORY_NORMALIZATION_MAP[category]
    return CATEGORY_NORMALIZATION_MAP.get(category, category)


def normalize_unit_category(
    unit,
    task_type: str | None = None,
    domain: str | None = None,
) -> None:
    """Normalize a mutable InformationUnit-like object in place."""
    category = getattr(unit, "category", getattr(unit, "semantic_category", ""))
    normalized = normalize_iu_category(category, getattr(unit, "text", None), task_type=task_type, domain=domain)
    if hasattr(unit, "category"):
        unit.category = normalized
    elif hasattr(unit, "semantic_category"):
        unit.semantic_category = normalized
