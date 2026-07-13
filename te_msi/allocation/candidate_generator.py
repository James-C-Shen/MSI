"""Action candidate generation for TE-MSI allocation."""

from __future__ import annotations

from typing import Any

from te_msi.categories import normalize_information_unit_category
from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import ActionCandidate
from te_msi.allocation.transforms import transform_information_unit


class ActionCandidateGenerator:
    """Generate all first-version action candidates for information units."""

    def generate_for_unit(self, unit: dict[str, Any], task: dict[str, Any]) -> list[ActionCandidate]:
        unit = normalize_information_unit_category(
            unit,
            domain=task.get("domain"),
            task_type=task.get("task_type"),
            copy_unit=True,
        )
        unit_id = str(unit.get("id", unit.get("uid", "")))
        candidates: list[ActionCandidate] = []
        for action in InformationAction:
            result = transform_information_unit(unit, action.value)
            candidates.append(
                ActionCandidate(
                    unit_id=unit_id,
                    action=action,
                    transformed_content=result.content,
                    visible_to_cloud=result.visible_to_cloud,
                    metadata={"transform": result.metadata},
                )
            )
        return candidates

    def generate(self, units: list[dict[str, Any]], task: dict[str, Any]) -> dict[str, list[ActionCandidate]]:
        return {
            str(unit.get("id", unit.get("uid", ""))): self.generate_for_unit(unit, task)
            for unit in units
        }
