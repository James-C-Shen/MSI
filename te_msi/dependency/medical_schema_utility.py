"""Schema utility for medical diagnosis dependency labels."""

from __future__ import annotations

from te_msi.dependency.medical_schema import MedicalTaskSchema
from te_msi.dependency.medical_slot_aligner import build_medical_slot_to_units


def _active_optional_slots(all_units: list | None, schema: MedicalTaskSchema, prompt: str | None) -> set[str]:
    if all_units is None:
        return set(schema.optional_slots)
    observed = set(build_medical_slot_to_units(all_units, schema, prompt=prompt))
    return observed & set(schema.optional_slots)


def compute_medical_schema_utility(
    selected_units: list,
    schema: MedicalTaskSchema,
    all_units: list | None = None,
    prompt: str | None = None,
) -> float:
    """Compute task utility coverage for selected medical Information Units."""
    active_slots = set(schema.required_slots) | _active_optional_slots(all_units, schema, prompt)
    weights = {**schema.required_slots, **schema.optional_slots}
    denominator = sum(weights[slot] for slot in active_slots if slot in weights)
    if denominator <= 0:
        return 0.0

    selected_by_slot = build_medical_slot_to_units(selected_units, schema, prompt=prompt)
    all_by_slot = build_medical_slot_to_units(all_units or selected_units, schema, prompt=prompt)
    numerator = 0.0
    for slot in active_slots:
        if slot not in weights:
            continue
        selected_count = len(selected_by_slot.get(slot, []))
        if selected_count <= 0:
            continue
        if slot == "symptom":
            total_count = max(1, len(all_by_slot.get(slot, [])))
            coverage = min(1.0, selected_count / total_count)
        else:
            coverage = 1.0
        numerator += weights[slot] * coverage

    selected_slots = set(selected_by_slot)
    for slots, bonus in schema.combo_rules:
        if all(slot in active_slots for slot in slots) and all(slot in selected_slots for slot in slots):
            numerator += bonus
            denominator += bonus

    return round(max(0.0, min(1.0, numerator / denominator)), 6)
