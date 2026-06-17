from __future__ import annotations

from msi_platform.models import InformationUnit, TaskSpec


class GreedyMSISelector:
    """Approximate MSI selection by maximizing utility per exposure cost."""

    def select(self, task: TaskSpec, units: list[InformationUnit]) -> list[InformationUnit]:
        selected: list[InformationUnit] = []
        utility = 0.0

        ranked = sorted(
            units,
            key=lambda unit: (
                -(unit.task_utility / max(unit.exposure_cost, 1e-6)),
                unit.exposure_cost,
                unit.unit_id,
            ),
        )
        for unit in ranked:
            if utility >= task.utility_threshold:
                break
            selected.append(unit)
            utility += unit.task_utility

        return selected

