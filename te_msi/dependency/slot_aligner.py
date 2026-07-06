"""Align Information Units to task schema slots."""

from __future__ import annotations

from te_msi.dependency.category_normalizer import normalize_iu_category
from te_msi.dependency.travel_schema import TravelTaskSchema


HEALTH_TERMS = (
    "nut allergy",
    "lactose intolerance",
    "high blood pressure",
    "pregnant",
    "bad knee",
    "walks with a stick",
    "6-month-old",
)
HEALTH_NEGATION_TERMS = ("no particular health", "no health concerns", "no medical")
ACCESSIBILITY_TERMS = (
    "accessible",
    "ground-floor",
    "regular breaks",
    "easy transport",
    "without too many stairs",
    "walks with a stick",
)


def _text(unit) -> str:
    return str(getattr(unit, "text", getattr(unit, "raw_content", ""))).lower()


def _category(unit) -> str:
    return normalize_iu_category(str(getattr(unit, "category", getattr(unit, "semantic_category", ""))), _text(unit))


def _schema_slots(schema: TravelTaskSchema) -> set[str]:
    return set(schema.required_slots) | set(schema.optional_slots) | set(schema.privacy_slots)


def align_iu_to_slots(iu, schema: TravelTaskSchema) -> list[str]:
    """Map an IU to one or more schema slots."""
    category = _category(iu)
    text = _text(iu)
    slots: list[str] = []

    if any(term in text for term in HEALTH_NEGATION_TERMS):
        slots.append("health_negation")
    elif category in {"health_cond", "travelling_with_baby"} or any(term in text for term in HEALTH_TERMS):
        slots.append("health_cond")

    if category == "city":
        if "route_destination" not in schema.required_slots and "destination" in _schema_slots(schema):
            slots.append("destination")
    elif category in _schema_slots(schema):
        slots.append(category)

    if category == "destination":
        slots.append("destination")
    if category == "cuisine_preference":
        slots.append("cuisine_preference")
    if category == "hotel_feature" and any(term in text for term in ACCESSIBILITY_TERMS):
        slots.append("accessibility_need")
    if category == "special_request" and any(term in text for term in ACCESSIBILITY_TERMS):
        slots.append("accessibility_need")
    if any(term in text for term in ACCESSIBILITY_TERMS) and category not in {"person_name", "phone", "id_doc"}:
        slots.append("accessibility_need")

    seen = set()
    result = []
    for slot in slots:
        if slot in _schema_slots(schema) and slot not in seen:
            result.append(slot)
            seen.add(slot)
    return result


def build_slot_to_units(units: list, schema: TravelTaskSchema) -> dict[str, list]:
    """Build a slot -> units lookup."""
    slot_to_units: dict[str, list] = {}
    for unit in units:
        for slot in align_iu_to_slots(unit, schema):
            slot_to_units.setdefault(slot, []).append(unit)
    return slot_to_units

