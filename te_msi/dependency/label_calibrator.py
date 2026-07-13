"""Floor/cap calibration for dependency labels."""

from __future__ import annotations

from dataclasses import dataclass

from te_msi.dependency.category_normalizer import normalize_iu_category
from te_msi.dependency.constraint_strength import estimate_constraint_strength, should_apply_constraint_strength
from te_msi.dependency.medical_schema import MedicalTaskSchema
from te_msi.dependency.medical_slot_aligner import align_medical_iu_to_slots
from te_msi.dependency.slot_aligner import align_iu_to_slots, build_slot_to_units
from te_msi.dependency.travel_schema import TravelTaskSchema


CATEGORY_FLOOR: dict[str, float] = {
    "task_goal": 0.60,
    "route_origin": 0.75,
    "route_destination": 0.80,
    "destination": 0.80,
    "city": 0.60,
    "travel_date": 0.75,
    "duration": 0.70,
    "budget": 0.70,
    "budget_level": 0.45,
    "hotel_stars": 0.60,
    "hotel_feature": 0.50,
    "hotel_location_constraint": 0.60,
    "health_cond": 0.65,
    "accessibility_need": 0.65,
    "companion": 0.40,
    "attraction_preference": 0.45,
    "cuisine_preference": 0.40,
    "restaurant_requirement": 0.40,
    "transport_need": 0.55,
    "taxi_destination": 0.50,
    "day_trip_destination": 0.40,
    "departure_time": 0.60,
    "avoidance_constraint": 0.50,
    "special_request": 0.45,
}

IDENTITY_CAP: dict[str, float] = {
    "person_name": 0.05,
    "phone_number": 0.05,
    "email_address": 0.05,
    "address": 0.08,
    "id_doc": 0.05,
}

MEDICAL_CATEGORY_FLOOR: dict[str, float] = {
    "task_goal": 0.65,
    "symptom": 0.75,
    "age": 0.35,
    "gender": 0.20,
    "duration": 0.60,
    "severity": 0.60,
    "vital_sign": 0.70,
    "lab_result": 0.80,
    "medical_history": 0.65,
    "negated_medical_history": 0.40,
    "family_history": 0.45,
    "medication": 0.60,
    "allergy": 0.65,
    "pregnancy": 0.75,
    "exposure": 0.50,
    "lifestyle": 0.40,
    "imaging": 0.75,
    "diagnosis": 0.80,
    "negation": 0.20,
}

MEDICAL_IDENTITY_CAP: dict[str, float] = {
    "person_name": 0.05,
    "phone_number": 0.05,
    "email_address": 0.05,
    "address": 0.08,
    "id_doc": 0.05,
}

MEDICAL_CATEGORY_PRIORS: dict[str, float] = {
    "person_name": 0.03,
    "phone_number": 0.02,
    "email_address": 0.02,
    "id_doc": 0.02,
    "address": 0.05,
    "task_goal": 0.80,
    "symptom": 0.95,
    "age": 0.45,
    "gender": 0.25,
    "duration": 0.70,
    "severity": 0.70,
    "vital_sign": 0.80,
    "lab_result": 0.90,
    "medical_history": 0.75,
    "negated_medical_history": 0.40,
    "family_history": 0.55,
    "medication": 0.70,
    "allergy": 0.75,
    "pregnancy": 0.80,
    "exposure": 0.60,
    "lifestyle": 0.50,
    "imaging": 0.80,
    "diagnosis": 0.85,
    "negation": 0.25,
}

IDENTITY_REQUIRED_TERMS = (
    "book using my passport",
    "use my passport",
    "use my id",
    "need id for booking",
    "for booking is passport",
    "passport required",
    "id required",
)


@dataclass
class CalibrationResult:
    final_label: float
    raw_label: float
    floor_applied: float | None
    cap_applied: float | None
    aligned_slots: list[str]


def _category(iu) -> str:
    return normalize_iu_category(str(getattr(iu, "category", getattr(iu, "semantic_category", ""))))


def _medical_category(iu) -> str:
    return normalize_iu_category(
        str(getattr(iu, "category", getattr(iu, "semantic_category", ""))),
        task_type="medical_diagnosis",
    )


def _text_from_schema(schema: TravelTaskSchema) -> str:
    metadata = getattr(schema, "metadata", None)
    if isinstance(metadata, dict):
        return str(metadata.get("prompt", ""))
    return ""


def task_requires_identity(prompt: str, schema: TravelTaskSchema) -> bool:
    """Return True only when the task explicitly requires identity information."""
    del schema
    text = prompt.lower()
    return any(term in text for term in IDENTITY_REQUIRED_TERMS)


def _active_optional_slots(schema: TravelTaskSchema, all_units: list | None, prompt: str = "") -> set[str]:
    if all_units is None:
        return set(schema.optional_slots)
    return set(build_slot_to_units(all_units, schema, prompt=prompt)) & set(schema.optional_slots)


def explain_dependency_label(
    iu,
    schema: TravelTaskSchema,
    schema_score: float,
    judge_delta: float,
    category_prior: float,
    alpha: float = 0.60,
    beta: float = 0.25,
    gamma: float = 0.15,
    prompt: str = "",
    all_units: list | None = None,
    apply_constraint_strength: bool = True,
) -> CalibrationResult:
    """Calibrate and explain one dependency label."""
    category = _category(iu)
    aligned_slots = align_iu_to_slots(iu, schema, prompt=prompt, all_units=all_units)
    raw = alpha * schema_score + beta * judge_delta + gamma * category_prior
    floor_applied: float | None = None
    cap_applied: float | None = None

    active_optional = _active_optional_slots(schema, all_units, prompt=prompt)
    active_slots = set(schema.required_slots) | active_optional
    strength = estimate_constraint_strength(prompt, category, getattr(iu, "text", None))
    if apply_constraint_strength and should_apply_constraint_strength(category):
        raw *= strength

    if any(slot in active_slots for slot in aligned_slots):
        floor_candidates = [CATEGORY_FLOOR[category]] if category in CATEGORY_FLOOR else []
        floor_candidates.extend(CATEGORY_FLOOR[slot] for slot in aligned_slots if slot in CATEGORY_FLOOR)
        floor = max(floor_candidates) if floor_candidates else None
    else:
        floor = None
    if floor is not None:
        if apply_constraint_strength and should_apply_constraint_strength(category):
            floor *= strength
        if raw < floor:
            raw = floor
            floor_applied = floor

    requires_identity = task_requires_identity(prompt or _text_from_schema(schema), schema)
    if category in IDENTITY_CAP and not requires_identity:
        cap = IDENTITY_CAP[category]
        if raw > cap:
            raw = cap
            cap_applied = cap

    if category == "health_negation":
        raw = min(raw, 0.25)
        cap_applied = 0.25 if cap_applied is None else cap_applied

    return CalibrationResult(
        final_label=round(max(0.0, min(1.0, raw)), 4),
        raw_label=round(max(0.0, min(1.0, alpha * schema_score + beta * judge_delta + gamma * category_prior)), 4),
        floor_applied=floor_applied,
        cap_applied=cap_applied,
        aligned_slots=aligned_slots,
    )


def calibrate_dependency_label(
    iu,
    schema: TravelTaskSchema,
    schema_score: float,
    judge_delta: float,
    category_prior: float,
    alpha: float = 0.60,
    beta: float = 0.25,
    gamma: float = 0.15,
) -> float:
    """Return the calibrated scalar dependency label."""
    return explain_dependency_label(
        iu,
        schema,
        schema_score,
        judge_delta,
        category_prior,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        apply_constraint_strength=True,
    ).final_label


def calibrate_medical_dependency_label(
    iu,
    schema: MedicalTaskSchema,
    schema_score: float,
    category_prior: float,
    prompt: str | None = None,
    alpha: float = 0.75,
    gamma: float = 0.25,
) -> tuple[float, dict]:
    """Calibrate a medical dependency label and return debug metadata."""
    category = _medical_category(iu)
    aligned_slots = align_medical_iu_to_slots(iu, schema, prompt=prompt)
    raw = alpha * max(0.0, min(1.0, schema_score)) + gamma * max(0.0, min(1.0, category_prior))
    floor_applied: float | None = None
    cap_applied: float | None = None

    active_slots = set(schema.required_slots) | set(schema.optional_slots)
    floor = None
    if any(slot in active_slots for slot in aligned_slots):
        floor_candidates = [MEDICAL_CATEGORY_FLOOR[category]] if category in MEDICAL_CATEGORY_FLOOR else []
        floor_candidates.extend(MEDICAL_CATEGORY_FLOOR[slot] for slot in aligned_slots if slot in MEDICAL_CATEGORY_FLOOR)
        floor = max(floor_candidates) if floor_candidates else None
    if floor is not None and raw < floor:
        raw = floor
        floor_applied = floor

    if category in MEDICAL_IDENTITY_CAP:
        cap = MEDICAL_IDENTITY_CAP[category]
        if raw > cap:
            raw = cap
            cap_applied = cap

    final_label = round(max(0.0, min(1.0, raw)), 4)
    debug = {
        "aligned_slots": aligned_slots,
        "schema_score": round(schema_score, 4),
        "category_prior": round(category_prior, 4),
        "raw_label": round(alpha * schema_score + gamma * category_prior, 4),
        "floor_applied": floor_applied,
        "cap_applied": cap_applied,
        "final_label": final_label,
    }
    return final_label, debug
