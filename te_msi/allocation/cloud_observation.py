"""Cloud observation construction from allocated information units."""

from __future__ import annotations

from typing import Any

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit, CloudObservation
from te_msi.categories import normalize_semantic_category


class CloudObservationBuilder:
    """Build the privacy-filtered observation visible to the cloud model."""

    def build(
        self,
        task: dict[str, Any],
        allocated_units: list[AllocatedInformationUnit],
        metadata: dict[str, Any] | None = None,
    ) -> CloudObservation:
        visible_units: list[dict[str, Any]] = []
        action_counts = {action.value: 0 for action in InformationAction}
        for unit in allocated_units:
            action_counts[unit.action.value] += 1
            if not unit.visible_to_cloud:
                continue
            visible_units.append(
                {
                    "id": unit.unit_id,
                    "semantic_category": normalize_semantic_category(
                        unit.semantic_category,
                        text=str(unit.raw_content or ""),
                        domain=task.get("domain"),
                        task_type=task.get("task_type"),
                    ),
                    "content": unit.transformed_content or "",
                    "action": unit.action.value,
                    "privacy_risk": float(unit.privacy_risk),
                    "task_dependency": float(unit.task_dependency),
                }
            )

        merged_metadata = {
            "num_total_units": len(allocated_units),
            "num_visible_units": len(visible_units),
            "actions": action_counts,
        }
        if metadata:
            merged_metadata.update(metadata)
        return CloudObservation(task=dict(task), visible_information_units=visible_units, metadata=merged_metadata)
