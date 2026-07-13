"""Estimate soft-constraint strength from prompt wording."""

from __future__ import annotations


STRENGTH_CATEGORIES = {
    "hotel_feature",
    "hotel_stars",
    "hotel_location_constraint",
    "attraction_preference",
    "cuisine_preference",
    "restaurant_requirement",
    "companion",
    "health_cond",
    "accessibility_need",
    "avoidance_constraint",
    "special_request",
    "transport_need",
    "day_trip_destination",
}

HARD_TERMS = ("must", "need", "required", "important", "only", "cannot", "avoid", "please don't", "is a must")
HEALTH_HARD_TERMS = ("nut allergy", "high blood pressure", "pregnant", "bad knee", "walks with a stick")
NORMAL_TERMS = ("want", "would like", "looking for", "hoping", "really want")
WEAK_TERMS = ("preferably", "if possible", "would be nice", "maybe", "any tips", "worth visiting", "if there's time")
VERY_WEAK_TERMS = ("worth visiting?", "if there's time")


def should_apply_constraint_strength(category: str) -> bool:
    return category in STRENGTH_CATEGORIES


def estimate_constraint_strength(prompt: str, category: str, text: str | None = None) -> float:
    """Return a multiplier for soft constraints."""
    if not should_apply_constraint_strength(category):
        return 1.0
    combined = f"{prompt} {text or ''}".lower()
    if category == "health_cond" and any(term in combined for term in HEALTH_HARD_TERMS):
        return 1.15
    if any(term in combined for term in VERY_WEAK_TERMS):
        return 0.75
    if any(term in combined for term in WEAK_TERMS):
        return 0.85
    if any(term in combined for term in HARD_TERMS):
        return 1.20
    if any(term in combined for term in NORMAL_TERMS):
        return 1.00
    return 1.00
