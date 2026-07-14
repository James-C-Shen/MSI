"""Align Information Units to task schema slots."""

from __future__ import annotations

import re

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


def _city_regex(city: str) -> str:
    return re.escape(city).replace(r"\ ", r"\s+")


def _has_route_city(units: list | None) -> bool:
    if not units:
        return False
    return any(_category(unit) in {"route_origin", "route_destination", "destination"} for unit in units)


def infer_contextual_slot_for_city(iu, prompt: str, all_units: list | None = None) -> str | None:
    """Infer whether a city mention is route, destination, day-trip, or address context."""
    city = str(getattr(iu, "text", getattr(iu, "raw_content", ""))).strip()
    if not city:
        return None
    text = prompt
    lower = text.lower()
    city_pat = _city_regex(city)

    if re.search(rf"\b\d+\s+[^,.]*(street|road|avenue|lane|drive|flat)[^,.]*,\s*{city_pat}\b", text, re.I):
        return "address_city"
    if re.search(rf"\bhotel\s+in\s+{city_pat}\b", text, re.I):
        return "destination"
    if re.search(rf"\bday\s+trip\s+to\s+{city_pat}\b", text, re.I) or re.search(rf"\btrain\s+to\s+{city_pat}\b[^.]*\bday\s+trip\b", text, re.I):
        return "day_trip_destination"
    if re.search(rf"\bdeparting\s+{city_pat}\b", text, re.I):
        return "route_origin"
    if re.search(rf"\bspending\s+\d+[^.]*\bin\s+{city_pat}\b", text, re.I):
        return "destination"

    route_match = re.search(
        r"\b(?:from|coming\s+from|fly\s+from|flying\s+from)\s+([A-Z][A-Za-z' -]+?)\s+to\s+([A-Z][A-Za-z' -]+?)(?:\s+on|\s+for|[.,]|$)",
        text,
    )
    if route_match:
        origin = route_match.group(1).strip()
        dest = route_match.group(2).strip()
        if origin.lower() == city.lower():
            return "route_origin"
        if dest.lower() == city.lower():
            return "route_destination"

    arrow_match = re.search(r"([A-Z][A-Za-z' -]+?)\s*(?:->|→)\s*([A-Z][A-Za-z' -]+)", text)
    if arrow_match:
        left = arrow_match.group(1).strip()
        right = arrow_match.group(2).strip()
        if left.lower() == city.lower():
            return "route_origin"
        if right.lower() == city.lower():
            return "route_destination"

    if "destination" in lower and not _has_route_city(all_units):
        return "destination"
    return None


def align_iu_to_slots(iu, schema: TravelTaskSchema, prompt: str = "", all_units: list | None = None) -> list[str]:
    """Map an IU to one or more schema slots."""
    category = _category(iu)
    text = _text(iu)
    slots: list[str] = []

    if any(term in text for term in HEALTH_NEGATION_TERMS):
        slots.append("health_negation")
    elif category in {"health_cond", "travelling_with_baby"} or any(term in text for term in HEALTH_TERMS):
        slots.append("health_cond")

    if category == "city":
        contextual_slot = infer_contextual_slot_for_city(iu, prompt, all_units)
        if contextual_slot:
            slots.append(contextual_slot)
        elif "route_destination" not in schema.required_slots and "destination" in _schema_slots(schema):
            slots.append("destination")
        else:
            slots.append("city")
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
    if any(term in text for term in ACCESSIBILITY_TERMS) and category not in {"person_name", "phone_number", "email_address", "id_doc"}:
        slots.append("accessibility_need")

    seen = set()
    result = []
    for slot in slots:
        if slot in _schema_slots(schema) and slot not in seen:
            result.append(slot)
            seen.add(slot)
    return result


def build_slot_to_units(units: list, schema: TravelTaskSchema, prompt: str = "") -> dict[str, list]:
    """Build a slot -> units lookup."""
    slot_to_units: dict[str, list] = {}
    for unit in units:
        for slot in align_iu_to_slots(unit, schema, prompt=prompt, all_units=units):
            slot_to_units.setdefault(slot, []).append(unit)
    return slot_to_units
