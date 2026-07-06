"""Normalize parser-specific IU categories into schema-level categories."""

from __future__ import annotations


CATEGORY_NORMALIZATION_MAP: dict[str, str] = {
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


def normalize_iu_category(category: str, text: str | None = None) -> str:
    """Return the schema-level category name for a parser category."""
    del text
    return CATEGORY_NORMALIZATION_MAP.get(category, category)


def normalize_unit_category(unit) -> None:
    """Normalize a mutable InformationUnit-like object in place."""
    category = getattr(unit, "category", getattr(unit, "semantic_category", ""))
    normalized = normalize_iu_category(category, getattr(unit, "text", None))
    if hasattr(unit, "category"):
        unit.category = normalized
    elif hasattr(unit, "semantic_category"):
        unit.semantic_category = normalized

