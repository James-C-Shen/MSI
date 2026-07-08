"""Cloud observation construction.

Builds the cloud-visible portion of the task from an allocation policy.
"""

from __future__ import annotations

from typing import Any

from te_msi.allocation.schemas import AllocatedInformationUnit, CloudObservation


class CloudObservationBuilder:
    """Construct a CloudObservation from allocated units.

    Only units where visible_to_cloud=True are included.
    """

    def build(
        self,
        task: dict[str, Any],
        allocated_units: list[AllocatedInformationUnit],
        metadata: dict[str, Any] | None = None,
    ) -> CloudObservation:
        """Build a cloud observation from allocated units."""
        visible_units: list[dict[str, Any]] = []
        action_counts: dict[str, int] = {
            "local": 0,
            "abstract": 0,
            "obfuscate": 0,
            "retain": 0,
        }

        for au in allocated_units:
            action_name = au.action.value
            action_counts[action_name] = action_counts.get(action_name, 0) + 1

            if au.visible_to_cloud:
                visible_units.append({
                    "id": au.unit_id,
                    "semantic_category": au.semantic_category,
                    "content": au.transformed_content,
                    "action": action_name,
                    "privacy_risk": au.privacy_risk,
                    "task_dependency": au.task_dependency,
                })

        base_metadata: dict[str, Any] = {
            "num_total_units": len(allocated_units),
            "num_visible_units": len(visible_units),
            "actions": action_counts,
        }
        if metadata:
            base_metadata.update(metadata)

        return CloudObservation(
            task=task,
            visible_information_units=visible_units,
            metadata=base_metadata,
        )
