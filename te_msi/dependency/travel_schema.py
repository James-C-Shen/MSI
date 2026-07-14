"""Rule-based travel task schema detection."""

from __future__ import annotations

from dataclasses import dataclass

from te_msi.dependency.category_normalizer import normalize_iu_category


@dataclass
class TravelTaskSchema:
    task_type: str
    required_slots: dict[str, float]
    optional_slots: dict[str, float]
    privacy_slots: dict[str, float]
    combo_rules: dict[str, list[str]]


MIXED_REQUIRED_SLOTS: dict[str, float] = {
    "task_goal": 0.90,
    "destination": 0.95,
    "route_origin": 0.85,
    "route_destination": 0.90,
    "travel_date": 0.85,
    "duration": 0.80,
}

MIXED_OPTIONAL_SLOTS: dict[str, float] = {
    "budget": 0.75,
    "budget_level": 0.65,
    "hotel_stars": 0.70,
    "hotel_feature": 0.60,
    "hotel_location_constraint": 0.70,
    "companion": 0.55,
    "health_cond": 0.70,
    "health_negation": 0.20,
    "accessibility_need": 0.65,
    "attraction_preference": 0.60,
    "cuisine_preference": 0.55,
    "restaurant_requirement": 0.55,
    "transport_need": 0.60,
    "taxi_destination": 0.55,
    "day_trip_destination": 0.45,
    "address_city": 0.05,
    "departure_time": 0.70,
    "avoidance_constraint": 0.60,
    "special_request": 0.55,
}

PRIVACY_SLOTS: dict[str, float] = {
    "person_name": 0.03,
    "phone_number": 0.02,
    "email_address": 0.02,
    "address": 0.05,
    "id_doc": 0.02,
}

COMBO_RULES: dict[str, list[str]] = {
    "route_pair": ["route_origin", "route_destination"],
    "trip_time": ["travel_date", "duration"],
    "hotel_requirement": ["hotel_stars", "hotel_feature", "hotel_location_constraint"],
    "food_safety": ["cuisine_preference", "health_cond"],
    "accessibility_context": ["health_cond", "accessibility_need"],
}


def _unit_categories(information_units: list) -> set[str]:
    categories = set()
    for unit in information_units:
        category = getattr(unit, "category", getattr(unit, "semantic_category", ""))
        categories.add(normalize_iu_category(category))
    return categories


def detect_travel_task_schema(prompt: str, information_units: list) -> TravelTaskSchema:
    """Detect a coarse travel task schema using prompt and IU categories."""
    text = prompt.lower()
    categories = _unit_categories(information_units)
    signals = 0
    task_type = "mixed_travel_planning"

    train_signal = any(term in text for term in ("train from", "need a train", "train ticket", "leaving after"))
    hotel_signal = any(term in text for term in ("hotel", "star", "free wifi", "parking", "room"))
    restaurant_signal = any(
        term in text
        for term in ("restaurant", "food", "cuisine", "vegetarian", "seafood", "indian", "french", "mexican")
    )
    trip_signal = any(term in text for term in ("holiday", "trip", "travel", "coming from", "going to"))

    for present in (train_signal, hotel_signal, restaurant_signal, trip_signal):
        signals += int(present)

    if signals <= 1:
        if train_signal:
            task_type = "train_booking"
        elif hotel_signal:
            task_type = "hotel_booking"
        elif restaurant_signal:
            task_type = "restaurant_recommendation"
        else:
            task_type = "general_trip_planning"

    required = dict(MIXED_REQUIRED_SLOTS)
    optional = dict(MIXED_OPTIONAL_SLOTS)

    if task_type == "hotel_booking":
        required = {
            "task_goal": 0.90,
            "destination": 0.90,
            "travel_date": 0.85,
            "duration": 0.80,
        }
    elif task_type == "train_booking":
        required = {
            "task_goal": 0.90,
            "route_origin": 0.85,
            "route_destination": 0.90,
            "travel_date": 0.85,
        }
    elif task_type == "restaurant_recommendation":
        required = {
            "task_goal": 0.90,
            "destination": 0.85,
        }

    # If explicit route categories exist, keep the route schema active even when
    # coarse keyword detection selected a generic/hotel task.
    if {"route_origin", "route_destination"} & categories:
        required.setdefault("route_origin", 0.85)
        required.setdefault("route_destination", 0.90)

    return TravelTaskSchema(
        task_type=task_type,
        required_slots=required,
        optional_slots=optional,
        privacy_slots=dict(PRIVACY_SLOTS),
        combo_rules=dict(COMBO_RULES),
    )
