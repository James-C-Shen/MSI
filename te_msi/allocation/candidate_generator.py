"""Action candidate generation for information units.

Generates four candidates per unit: Local, Abstract, Obfuscate, Retain.
"""

from __future__ import annotations

from typing import Any

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import ActionCandidate
from te_msi.allocation.transforms import (
    abstract_information_unit,
    obfuscate_information_unit,
)


class ActionCandidateGenerator:
    """Generate action candidates for each information unit."""

    def generate_for_unit(
        self, unit: dict[str, Any], task: dict[str, Any]  # noqa: ARG002  # reserved for future use
    ) -> list[ActionCandidate]:
        """Generate the four fixed candidates for a single information unit."""
        unit_id = str(unit.get("id", ""))
        raw_content = str(unit.get("raw_content", ""))

        return [
            # 1. Local – keep on-device, not visible to cloud
            ActionCandidate(
                unit_id=unit_id,
                action=InformationAction.LOCAL,
                transformed_content=None,
                visible_to_cloud=False,
            ),
            # 2. Abstract – semantic abstraction
            ActionCandidate(
                unit_id=unit_id,
                action=InformationAction.ABSTRACT,
                transformed_content=abstract_information_unit(unit),
                visible_to_cloud=True,
            ),
            # 3. Obfuscate – reduced precision
            ActionCandidate(
                unit_id=unit_id,
                action=InformationAction.OBFUSCATE,
                transformed_content=obfuscate_information_unit(unit),
                visible_to_cloud=True,
            ),
            # 4. Retain – original content preserved for cloud
            ActionCandidate(
                unit_id=unit_id,
                action=InformationAction.RETAIN,
                transformed_content=raw_content,
                visible_to_cloud=True,
            ),
        ]

    def generate(
        self, units: list[dict[str, Any]], task: dict[str, Any]
    ) -> dict[str, list[ActionCandidate]]:
        """Generate candidates for all units.

        Returns:
            dict mapping unit_id → list of ActionCandidate.
        """
        result: dict[str, list[ActionCandidate]] = {}
        for unit in units:
            uid = str(unit.get("id", ""))
            result[uid] = self.generate_for_unit(unit, task)
        return result
