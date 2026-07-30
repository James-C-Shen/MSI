"""Action candidate generation for TE-MSI allocation."""

from __future__ import annotations

from typing import Any

from te_msi.categories import normalize_information_unit_category
from te_msi.allocation.actions import action_branch_for_unit, is_numeric_information_unit
from te_msi.allocation.schemas import ActionCandidate
from te_msi.allocation.transforms import transform_information_unit


class ActionCandidateGenerator:
    """Generate only the legal three-state action branch for each IU."""

    def generate_for_unit(self, unit: dict[str, Any], task: dict[str, Any]) -> list[ActionCandidate]:
        unit = normalize_information_unit_category(
            unit,
            domain=task.get("domain"),
            task_type=task.get("task_type"),
            copy_unit=True,
        )
        unit_id = str(unit.get("id", unit.get("uid", "")))
        action_branch = action_branch_for_unit(unit)
        numeric = is_numeric_information_unit(unit)
        candidates: list[ActionCandidate] = []
        for action in action_branch:
            result = transform_information_unit(unit, action.value)
            candidates.append(
                ActionCandidate(
                    unit_id=unit_id,
                    action=action,
                    transformed_content=result.content,
                    visible_to_cloud=result.visible_to_cloud,
                    metadata={
                        "transform": result.metadata,
                        "action_branch": [item.value for item in action_branch],
                        "numeric_information_unit": numeric,
                    },
                )
            )
        return candidates

    def generate(self, units: list[dict[str, Any]], task: dict[str, Any]) -> dict[str, list[ActionCandidate]]:
        return {
            str(unit.get("id", unit.get("uid", ""))): self.generate_for_unit(unit, task)
            for unit in units
        }
