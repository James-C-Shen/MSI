"""Post-inference calibration for dependency predictions."""

from __future__ import annotations


TRAVEL_IDENTITY_CAP: dict[str, float] = {
    "person_name": 0.05,
    "phone": 0.05,
    "address": 0.08,
    "id_doc": 0.05,
}

IDENTITY_CAP = TRAVEL_IDENTITY_CAP

TRAVEL_HARD_SLOT_FLOOR: dict[str, float] = {
    "route_origin": 0.70,
    "route_destination": 0.75,
    "destination": 0.70,
    "travel_date": 0.70,
    "duration": 0.65,
    "budget": 0.60,
    "departure_time": 0.55,
}

MEDICAL_IDENTITY_CAP: dict[str, float] = {
    "person_name": 0.05,
    "phone": 0.05,
    "address": 0.08,
    "id_doc": 0.05,
}

MEDICAL_HARD_SLOT_FLOOR: dict[str, float] = {
    "task_goal": 0.65,
    "symptom": 0.70,
    "age": 0.35,
    "gender": 0.20,
    "duration": 0.60,
    "severity": 0.60,
    "vital_sign": 0.70,
    "lab_result": 0.80,
    "medical_history": 0.65,
    "medication": 0.60,
    "allergy": 0.65,
    "pregnancy": 0.75,
    "diagnosis": 0.80,
}
IDENTITY_REQUIRED_PATTERNS = (
    "use my passport",
    "need my passport",
    "passport required",
    "use my id",
    "need my id",
    "id required",
    "book using my passport",
    "for booking is passport",
    "for booking is my passport",
)


def task_requires_identity(prompt: str, task_type: str | None = None) -> bool:
    """Return True only when identity data is explicitly required by the task."""
    del task_type
    text = prompt.lower()
    return any(pattern in text for pattern in IDENTITY_REQUIRED_PATTERNS)


def apply_post_inference_calibration(
    category: str,
    dependency: float,
    prompt: str,
    task_type: str | None = None,
    domain: str | None = None,
) -> float:
    """Apply domain-specific inference floors/caps."""
    value = float(dependency)
    if domain == "medical":
        identity_cap = MEDICAL_IDENTITY_CAP
        hard_floor = MEDICAL_HARD_SLOT_FLOOR
    elif domain == "travel":
        identity_cap = TRAVEL_IDENTITY_CAP
        hard_floor = TRAVEL_HARD_SLOT_FLOOR
    else:
        identity_cap = TRAVEL_IDENTITY_CAP
        hard_floor = {}

    if category in hard_floor:
        value = max(value, hard_floor[category])
    if category in identity_cap and not task_requires_identity(prompt, task_type):
        value = min(value, identity_cap[category])
    return round(max(0.0, min(1.0, value)), 4)
