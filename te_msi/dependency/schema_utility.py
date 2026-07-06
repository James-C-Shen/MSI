"""Deterministic schema utility for selected Information Units."""

from __future__ import annotations

from te_msi.dependency.slot_aligner import align_iu_to_slots, build_slot_to_units
from te_msi.dependency.travel_schema import TravelTaskSchema


def _active_slot_weights(schema: TravelTaskSchema, all_units: list | None) -> dict[str, float]:
    if all_units is None:
        return dict(schema.required_slots)
    active: dict[str, float] = {}
    slot_to_units = build_slot_to_units(all_units, schema)
    for slot, weight in schema.required_slots.items():
        if slot in slot_to_units:
            active[slot] = weight
    for slot, weight in schema.optional_slots.items():
        if slot in slot_to_units:
            active[slot] = weight
    return active


def _covered_slots(units: list, schema: TravelTaskSchema) -> set[str]:
    covered: set[str] = set()
    for unit in units:
        covered.update(align_iu_to_slots(unit, schema))
    return covered


def compute_schema_utility(
    selected_units: list,
    schema: TravelTaskSchema,
    all_units: list | None = None,
) -> float:
    """Compute U(T,S) as covered active slot weight over total active weight."""
    active_weights = _active_slot_weights(schema, all_units)
    if not active_weights:
        return 0.0

    covered = _covered_slots(selected_units, schema)
    denominator = sum(active_weights.values())
    numerator = sum(weight for slot, weight in active_weights.items() if slot in covered)
    base_utility = numerator / denominator if denominator else 0.0

    combo_bonus = 0.0
    if {"route_origin", "route_destination"}.issubset(covered):
        combo_bonus += 0.05
    if {"travel_date", "duration"}.issubset(covered):
        combo_bonus += 0.05
    if {"health_cond", "cuisine_preference"}.issubset(covered):
        combo_bonus += 0.03

    return min(1.0, base_utility + combo_bonus)
