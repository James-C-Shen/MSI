"""Action candidate generation for TE-MSI allocation."""

from __future__ import annotations

from typing import Any

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import ActionCandidate
from te_msi.allocation.transforms import abstract_information_unit, obfuscate_information_unit


class ActionCandidateGenerator:
    """Generate all first-version action candidates for information units."""

    def generate_for_unit(self, unit: dict[str, Any], task: dict[str, Any]) -> list[ActionCandidate]:
        del task
        unit_id = str(unit.get("id", unit.get("uid", "")))
        raw_content = str(unit.get("raw_content", unit.get("text", "")))
        return [
            ActionCandidate(unit_id, InformationAction.LOCAL, None, False),
            ActionCandidate(unit_id, InformationAction.ABSTRACT, abstract_information_unit(unit), True),
            ActionCandidate(unit_id, InformationAction.OBFUSCATE, obfuscate_information_unit(unit), True),
            ActionCandidate(unit_id, InformationAction.RETAIN, raw_content, True),
        ]

    def generate(self, units: list[dict[str, Any]], task: dict[str, Any]) -> dict[str, list[ActionCandidate]]:
        return {
            str(unit.get("id", unit.get("uid", ""))): self.generate_for_unit(unit, task)
            for unit in units
        }
