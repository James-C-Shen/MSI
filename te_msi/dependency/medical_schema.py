"""Medical diagnosis task schema for dependency labeling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from te_msi.dependency.category_normalizer import normalize_iu_category


@dataclass
class MedicalTaskSchema:
    task_type: str = "medical_diagnosis"
    required_slots: dict[str, float] = field(default_factory=dict)
    optional_slots: dict[str, float] = field(default_factory=dict)
    privacy_slots: set[str] = field(default_factory=set)
    combo_rules: list[tuple[tuple[str, ...], float]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


MEDICAL_REQUIRED_SLOTS = {
    "task_goal": 0.90,
    "symptom": 1.00,
}

MEDICAL_OPTIONAL_SLOTS = {
    "age": 0.45,
    "gender": 0.25,
    "duration": 0.65,
    "severity": 0.65,
    "vital_sign": 0.75,
    "lab_result": 0.85,
    "medical_history": 0.75,
    "negated_medical_history": 0.35,
    "family_history": 0.55,
    "medication": 0.70,
    "allergy": 0.70,
    "pregnancy": 0.80,
    "exposure": 0.60,
    "lifestyle": 0.50,
    "negation": 0.35,
    "imaging": 0.80,
    "diagnosis": 0.80,
}

MEDICAL_PRIVACY_SLOTS = {"person_name", "phone_number", "email_address", "id_doc", "address"}

MEDICAL_COMBO_RULES = [
    (("symptom", "duration"), 0.04),
    (("symptom", "severity"), 0.04),
    (("vital_sign", "lab_result"), 0.04),
    (("age", "gender"), 0.02),
    (("medication", "allergy"), 0.03),
    (("medical_history", "symptom"), 0.03),
]


def detect_medical_task_schema(
    prompt: str,
    units: list | None = None,
    task_type: str = "medical_diagnosis",
) -> MedicalTaskSchema:
    """Build a medical diagnosis schema with prompt metadata."""
    categories: set[str] = set()
    for unit in units or []:
        category = getattr(unit, "category", getattr(unit, "semantic_category", ""))
        categories.add(normalize_iu_category(str(category), task_type=task_type))
    return MedicalTaskSchema(
        task_type=task_type,
        required_slots=dict(MEDICAL_REQUIRED_SLOTS),
        optional_slots=dict(MEDICAL_OPTIONAL_SLOTS),
        privacy_slots=set(MEDICAL_PRIVACY_SLOTS),
        combo_rules=list(MEDICAL_COMBO_RULES),
        metadata={"prompt": prompt, "observed_categories": sorted(categories)},
    )
