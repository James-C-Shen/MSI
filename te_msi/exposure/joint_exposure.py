from __future__ import annotations

from itertools import combinations

from te_msi.schemas import Action, InformationUnit, Policy


def compute_joint_exposure(units: list[InformationUnit], policy: Policy) -> float:
    exposed = [unit for unit in units if policy.actions[unit.uid] != Action.LOCAL]
    total = 0.0
    for left, right in combinations(exposed, 2):
        link = min(1.0, 0.2 + 0.4 * max(left.rarity, right.rarity) + 0.2 * (left.task_dependency + right.task_dependency))
        total += 0.05 * link * left.sensitivity * right.sensitivity
    return total

