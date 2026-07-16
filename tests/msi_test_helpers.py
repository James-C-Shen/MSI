from __future__ import annotations

from typing import Callable

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import (
    AllocatedInformationUnit, AllocationPolicy, ExposureEstimate, MSISearchOutcome,
    MSIStatus, UtilityEstimate,
)


def allocated(unit_id: str, action: str, *, content: str | None = None) -> AllocatedInformationUnit:
    action_enum = InformationAction(action)
    raw = content or f"raw-{unit_id}"
    transformed = None if action_enum is InformationAction.LOCAL else (
        raw if action_enum is InformationAction.RETAIN else f"{action}-{unit_id}"
    )
    return AllocatedInformationUnit(
        unit_id=unit_id, raw_content=raw, semantic_category="medical_condition",
        privacy_risk=0.5, task_dependency=0.5, action=action_enum,
        transformed_content=transformed,
        visible_to_cloud=action_enum is not InformationAction.LOCAL,
    )


def policy(
    name: str,
    actions: list[str],
    *,
    exposure: float = 0.2,
    utility: float = 0.9,
    end_task: bool = True,
    communication_cost: float | None = None,
) -> AllocationPolicy:
    details = {}
    if communication_cost is not None:
        details["communication_cost"] = communication_cost
    return AllocationPolicy(
        name=name,
        allocated_units=[allocated(f"I{i}", action) for i, action in enumerate(actions, 1)],
        exposure=ExposureEstimate(exposure, details),
        utility=UtilityEstimate(utility, {
            "estimator": "test_utility",
            "is_end_task_utility": end_task,
            "utility_evidence_type": "official_end_task_metric" if end_task else "dependency_surrogate",
        }),
    )


def outcome_for(policy_value: AllocationPolicy, status: MSIStatus = MSIStatus.APPROXIMATE) -> MSISearchOutcome:
    feasible = status in {MSIStatus.EXACT, MSIStatus.APPROXIMATE}
    return MSISearchOutcome(
        selected_policy=policy_value,
        msi_policy=policy_value if feasible else None,
        fallback_policy=None if feasible else policy_value,
        status=status,
        utility_threshold=0.8,
        evaluated_states=4,
        evaluated_feasible_states=1 if feasible else 0,
        search_complete=status is MSIStatus.EXACT,
        optimality_guarantee=status is MSIStatus.EXACT,
        optimality_scope="full_candidate_action_space" if status is MSIStatus.EXACT else "evaluated_feasible_states",
    )


class ActionExposure:
    def __init__(self, score: Callable[[tuple[str, ...]], float]) -> None:
        self.score = score

    def estimate(self, observation, policy_value):
        del observation
        state = tuple(unit.action.value for unit in policy_value.allocated_units)
        return ExposureEstimate(self.score(state), {"communication_cost": len(state)})


class ActionUtility:
    def __init__(self, score: Callable[[tuple[str, ...]], float], *, end_task: bool = True) -> None:
        self.score = score
        self.end_task = end_task

    def estimate(self, observation, policy_value):
        del observation
        state = tuple(unit.action.value for unit in policy_value.allocated_units)
        return UtilityEstimate(self.score(state), {
            "estimator": "test_utility",
            "is_end_task_utility": self.end_task,
            "utility_evidence_type": "official_end_task_metric" if self.end_task else "dependency_surrogate",
        })


def source_units(count: int) -> list[dict[str, object]]:
    return [{
        "id": f"I{i}", "raw_content": f"value-{i}", "semantic_category": "medical_condition",
        "privacy_risk": 0.5, "task_dependency": 0.0,
    } for i in range(1, count + 1)]
