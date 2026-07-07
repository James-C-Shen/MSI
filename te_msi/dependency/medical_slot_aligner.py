"""Align medical Information Units to schema slots."""

from __future__ import annotations

from te_msi.dependency.category_normalizer import normalize_iu_category
from te_msi.dependency.medical_schema import MedicalTaskSchema


MEDICAL_CATEGORY_TO_SLOTS: dict[str, tuple[str, ...]] = {
    "task_goal": ("task_goal",),
    "symptom": ("symptom",),
    "age": ("age",),
    "gender": ("gender",),
    "duration": ("duration",),
    "severity": ("severity",),
    "vital_sign": ("vital_sign",),
    "lab_result": ("lab_result",),
    "medical_history": ("medical_history",),
    "negated_medical_history": ("negated_medical_history",),
    "family_history": ("family_history",),
    "medication": ("medication",),
    "allergy": ("allergy",),
    "pregnancy": ("pregnancy",),
    "exposure": ("exposure",),
    "lifestyle": ("lifestyle",),
    "negation": ("negation",),
    "imaging": ("imaging",),
    "diagnosis": ("diagnosis",),
}


def _category(unit) -> str:
    raw = getattr(unit, "category", getattr(unit, "semantic_category", ""))
    return normalize_iu_category(str(raw), task_type="medical_diagnosis")


def align_medical_iu_to_slots(
    iu,
    schema: MedicalTaskSchema,
    prompt: str | None = None,
) -> list[str]:
    """Return active medical slots represented by an IU."""
    del prompt
    category = _category(iu)
    slots = MEDICAL_CATEGORY_TO_SLOTS.get(category, ())
    valid_slots = set(schema.required_slots) | set(schema.optional_slots)
    return [slot for slot in slots if slot in valid_slots]


def build_medical_slot_to_units(
    units: list,
    schema: MedicalTaskSchema,
    prompt: str | None = None,
) -> dict[str, list]:
    """Group units by aligned medical schema slot."""
    slot_to_units: dict[str, list] = {}
    for unit in units:
        for slot in align_medical_iu_to_slots(unit, schema, prompt=prompt):
            slot_to_units.setdefault(slot, []).append(unit)
    return slot_to_units
