"""Post-inference calibration for dependency predictions."""

from __future__ import annotations

import re

from te_msi.categories import normalize_semantic_category


TRAVEL_IDENTITY_CAP: dict[str, float] = {
    "person_name": 0.05,
    "phone_number": 0.05,
    "email_address": 0.05,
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
    "phone_number": 0.05,
    "email_address": 0.05,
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
    "negated_medical_history": 0.40,
    "medication": 0.60,
    "allergy": 0.65,
    "pregnancy": 0.75,
    "diagnosis": 0.80,
}

MEDICAL_CATEGORY_CAP: dict[str, float] = {
    "negated_medical_history": 0.50,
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
    return apply_post_inference_calibration_with_debug(
        category,
        dependency,
        prompt,
        task_type=task_type,
        domain=domain,
    )[0]


def infer_medical_context_flags(prompt: str) -> dict[str, bool]:
    """Infer broad medical scenario flags for dynamic post-calibration floors."""
    text = prompt.lower()
    ages = [int(value) for value in re.findall(r"\b(\d{1,3})-year-old\b", text)]
    return {
        "cardiovascular": any(
            term in text
            for term in (
                "chest pain",
                "chest discomfort",
                "shortness of breath",
                "blood pressure",
                "hypertension",
                "heart rate",
                "tachycardia",
                "bradycardia",
                "stroke",
                "heart",
                "cardiac",
                "coronary",
                "myocardial",
                "palpitations",
            )
        ),
        "geriatric": any(term in text for term in ("elderly", "older adult", "geriatric")) or any(age >= 65 for age in ages),
        "pediatric": any(term in text for term in ("infant", "child", "pediatric", "newborn", "toddler", "teenager")) or any(age <= 12 for age in ages),
        "sex_specific": any(term in text for term in ("pregnancy", "pregnant", "gynecologic", "menstrual", "breast", "prostate", "testicular", "ovarian", "uterine")),
        "pregnancy_related": any(term in text for term in ("pregnancy", "pregnant", "gestational")),
    }


def _medical_floor_with_reason(category: str, prompt: str) -> tuple[float | None, list[str]]:
    floor = MEDICAL_HARD_SLOT_FLOOR.get(category)
    reasons: list[str] = []
    if floor is not None:
        reasons.append(f"medical_hard_slot_floor:{category}")
    flags = infer_medical_context_flags(prompt)
    if category == "age":
        if flags["cardiovascular"] and (floor is None or floor < 0.45):
            floor = 0.45
            reasons.append("age_floor_cardiovascular")
        if flags["geriatric"] and (floor is None or floor < 0.45):
            floor = 0.45
            reasons.append("age_floor_geriatric")
        if flags["pediatric"] and (floor is None or floor < 0.50):
            floor = 0.50
            reasons.append("age_floor_pediatric")
    elif category == "gender" and (flags["sex_specific"] or flags["pregnancy_related"]) and (floor is None or floor < 0.45):
        floor = 0.45
        reasons.append("gender_floor_sex_specific")
    elif category == "vital_sign" and flags["cardiovascular"] and (floor is None or floor < 0.75):
        floor = 0.75
        reasons.append("vital_floor_cardiovascular")
    elif category == "medical_history" and flags["cardiovascular"] and (floor is None or floor < 0.70):
        floor = 0.70
        reasons.append("medical_history_floor_cardiovascular")
    return floor, reasons


def apply_post_inference_calibration_with_debug(
    category: str,
    dependency: float,
    prompt: str,
    task_type: str | None = None,
    domain: str | None = None,
) -> tuple[float, dict]:
    """Apply domain-specific inference floors/caps."""
    category = normalize_semantic_category(
        category,
        domain=domain,
        task_type=task_type,
    )
    value = float(dependency)
    raw_value = value
    floor_applied: float | None = None
    cap_applied: float | None = None
    reasons: list[str] = []
    if domain == "medical":
        identity_cap = MEDICAL_IDENTITY_CAP
        floor, floor_reasons = _medical_floor_with_reason(category, prompt)
    elif domain == "travel":
        identity_cap = TRAVEL_IDENTITY_CAP
        floor = TRAVEL_HARD_SLOT_FLOOR.get(category)
        floor_reasons = [f"travel_hard_slot_floor:{category}"] if floor is not None else []
    else:
        identity_cap = TRAVEL_IDENTITY_CAP
        floor = None
        floor_reasons = []

    if floor is not None and value < floor:
        value = floor
        floor_applied = floor
        reasons.extend(floor_reasons)
    if domain == "medical":
        category_cap = MEDICAL_CATEGORY_CAP.get(category)
        if category_cap is not None and value > category_cap:
            value = category_cap
            cap_applied = category_cap
            reasons.append(f"medical_category_cap:{category}")
    if category in identity_cap and not task_requires_identity(prompt, task_type):
        cap = identity_cap[category]
        if value > cap:
            value = cap
            cap_applied = cap
            reasons.append(f"identity_cap:{category}")
    calibrated = round(max(0.0, min(1.0, value)), 4)
    return calibrated, {
        "raw_dependency": round(max(0.0, min(1.0, raw_value)), 4),
        "calibrated_dependency": calibrated,
        "floor_applied": floor_applied,
        "cap_applied": cap_applied,
        "calibration_reason": reasons,
    }
