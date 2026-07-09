"""Constrained action search interfaces and bootstrap policy."""

from __future__ import annotations

from typing import Any

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.exposure_estimator import BaseExposureEstimator
from te_msi.allocation.schemas import ActionCandidate, AllocatedInformationUnit, AllocationPolicy
from te_msi.allocation.transforms import transform_information_unit
from te_msi.allocation.utility_estimator import BaseUtilityEstimator


IDENTITY_CATEGORIES = {"person_name", "name", "phone", "id_doc", "address"}


class BaseConstrainedActionSearcher:
    def search(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
    ) -> AllocationPolicy:
        raise NotImplementedError


class BootstrapConstrainedActionSearcher(BaseConstrainedActionSearcher):
    """Rule-based bootstrap policy.

    TODO: replace with Beam Search, MCTS, or constrained optimization.
    """

    def search(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
    ) -> AllocationPolicy:
        allocated_units = [self._allocate_unit(unit, candidates) for unit in units]
        policy = AllocationPolicy(
            name="bootstrap_rule_based_policy",
            allocated_units=allocated_units,
            metadata={"search_algorithm": "bootstrap_rule_based_placeholder"},
        )
        observation = CloudObservationBuilder().build(task, allocated_units)
        policy.exposure = exposure_estimator.estimate(observation, policy)
        policy.utility = utility_estimator.estimate(observation, policy)
        satisfied = policy.utility.utility >= utility_threshold
        policy.metadata.update(
            {
                "utility_threshold": float(utility_threshold),
                "utility_constraint_satisfied": bool(satisfied),
                "note": "Bootstrap searcher does not optimize constraints yet.",
            }
        )
        return policy

    def _allocate_unit(
        self,
        unit: dict[str, Any],
        candidates: dict[str, list[ActionCandidate]],
    ) -> AllocatedInformationUnit:
        unit_id = str(unit.get("id", unit.get("uid", "")))
        category = str(unit.get("semantic_category", unit.get("category", "unknown")))
        dependency = float(unit.get("task_dependency", unit.get("dependency", 0.0)) or 0.0)
        if category in IDENTITY_CATEGORIES:
            action = InformationAction.LOCAL
        elif category == "task_goal":
            action = InformationAction.RETAIN
        elif dependency >= 0.70:
            action = InformationAction.RETAIN
        elif dependency >= 0.35:
            action = InformationAction.OBFUSCATE
        else:
            action = InformationAction.LOCAL
        candidate = self._candidate_for_action(candidates.get(unit_id, []), action)
        if candidate is None:
            transform = transform_information_unit(unit, action.value)
            transformed_content = transform.content
            visible_to_cloud = transform.visible_to_cloud
            transform_metadata = transform.metadata
        else:
            transformed_content = candidate.transformed_content
            visible_to_cloud = candidate.visible_to_cloud
            transform_metadata = candidate.metadata.get("transform", {})
        metadata = {"source_unit": dict(unit)}
        metadata["transform"] = transform_metadata
        return AllocatedInformationUnit(
            unit_id=unit_id,
            raw_content=str(unit.get("raw_content", unit.get("text", ""))),
            semantic_category=category,
            privacy_risk=float(unit.get("privacy_risk", 0.0) or 0.0),
            task_dependency=dependency,
            action=action,
            transformed_content=transformed_content,
            visible_to_cloud=visible_to_cloud,
            span=unit.get("span"),
            metadata=metadata,
        )

    @staticmethod
    def _candidate_for_action(candidates: list[ActionCandidate], action: InformationAction) -> ActionCandidate | None:
        for candidate in candidates:
            if candidate.action == action:
                return candidate
        return None
