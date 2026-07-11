"""Constrained action search interfaces and bootstrap policy."""

from __future__ import annotations

import heapq
import itertools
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


class OperationalizePriorityQueueSearcher(BaseConstrainedActionSearcher):
    """Utility-constrained priority-queue search adapted from the baseline.

    The upstream Operationalize-Data-Minimization search starts with a
    redact/abstract transformation and relaxes one entity at a time when the
    transformed answer fails the utility check. Here the same state search is
    expressed over MSI's four actions and its estimator interfaces. A state is
    an action assignment for all information units; neighboring states advance
    one unit toward a less transformed action.
    """

    def __init__(self, max_evaluations: int = 128) -> None:
        if max_evaluations < 1:
            raise ValueError("max_evaluations must be positive")
        self.max_evaluations = int(max_evaluations)

    def search(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
    ) -> AllocationPolicy:
        ladders = {
            self._unit_id(unit): self._action_ladder(unit)
            for unit in units
        }
        initial = tuple(
            self._initial_action(unit, ladders[self._unit_id(unit)])
            for unit in units
        )
        queue: list[tuple[float, int, int, tuple[str, ...]]] = []
        counter = itertools.count()
        heapq.heappush(queue, (0.0, 0, next(counter), initial))
        visited: set[tuple[str, ...]] = set()
        evaluations: list[dict[str, Any]] = []
        best: tuple[float, float, AllocationPolicy] | None = None
        satisfied_policy: AllocationPolicy | None = None

        while queue and len(evaluations) < self.max_evaluations:
            _, steps, _, state = heapq.heappop(queue)
            if state in visited:
                continue
            visited.add(state)
            policy = self._build_policy(task, units, candidates, state)
            observation = CloudObservationBuilder().build(task, policy.allocated_units)
            policy.exposure = exposure_estimator.estimate(observation, policy)
            policy.utility = utility_estimator.estimate(observation, policy)
            utility = float(policy.utility.utility)
            exposure = float(policy.exposure.total_exposure)
            evaluations.append(
                {
                    "state": self._state_map(units, state),
                    "utility": utility,
                    "exposure": exposure,
                    "utility_constraint_satisfied": utility >= float(utility_threshold),
                }
            )
            if best is None or (utility, -exposure) > (best[0], -best[1]):
                best = (utility, exposure, policy)
            if utility >= float(utility_threshold):
                satisfied_policy = policy
                break

            for index, unit in enumerate(units):
                ladder = ladders[self._unit_id(unit)]
                current_index = ladder.index(state[index])
                if current_index + 1 >= len(ladder):
                    continue
                next_state = list(state)
                next_state[index] = ladder[current_index + 1]
                next_state_tuple = tuple(next_state)
                if next_state_tuple in visited:
                    continue
                # Prefer states that expose less information first. The
                # exposure is evaluated when popped, so this stable action
                # cost provides a deterministic lower-bound ordering.
                priority = self._state_cost(next_state_tuple, units)
                heapq.heappush(queue, (priority, steps + 1, next(counter), next_state_tuple))

        selected = satisfied_policy or (best[2] if best is not None else self._build_policy(task, units, candidates, initial))
        selected.metadata.update(
            {
                "search_algorithm": "operationalize_priority_queue_v1",
                "utility_threshold": float(utility_threshold),
                "utility_constraint_satisfied": bool(
                    selected.utility is not None and selected.utility.utility >= float(utility_threshold)
                ),
                "max_evaluations": self.max_evaluations,
                "evaluations": len(evaluations),
                "visited_states": len(visited),
                "initial_action_map": self._state_map(units, initial),
                "final_action_map": self._state_map(
                    units,
                    tuple(unit.action.value for unit in selected.allocated_units),
                ),
                "search_trace": evaluations,
                "baseline_action_mapping": {
                    "redact": "obfuscate",
                    "abstract": "abstract",
                    "retain": "retain",
                },
            }
        )
        return selected

    @staticmethod
    def _unit_id(unit: dict[str, Any]) -> str:
        return str(unit.get("id", unit.get("uid", "")))

    @staticmethod
    def _category(unit: dict[str, Any]) -> str:
        return str(unit.get("semantic_category", unit.get("category", "unknown")) or "unknown")

    def _action_ladder(self, unit: dict[str, Any]) -> tuple[str, ...]:
        metadata = unit.get("metadata") if isinstance(unit.get("metadata"), dict) else {}
        configured = metadata.get("action_ladder")
        if isinstance(configured, list) and configured:
            ladder = tuple(str(action) for action in configured)
        elif metadata.get("baseline_frozen"):
            ladder = ("retain",)
        else:
            ladder = ("local", "obfuscate", "abstract", "retain")
        invalid = set(ladder) - {action.value for action in InformationAction}
        if invalid:
            raise ValueError(f"Unsupported action ladder values: {sorted(invalid)}")
        return ladder

    def _initial_action(self, unit: dict[str, Any], ladder: tuple[str, ...]) -> str:
        metadata = unit.get("metadata") if isinstance(unit.get("metadata"), dict) else {}
        if metadata.get("baseline_entity") and "obfuscate" in ladder:
            return "obfuscate"
        category = self._category(unit)
        dependency = float(unit.get("task_dependency", unit.get("dependency", 0.0)) or 0.0)
        if category == "task_goal" or dependency >= 0.70:
            return ladder[-1]
        if dependency >= 0.35 and "obfuscate" in ladder:
            return "obfuscate"
        return ladder[0]

    @staticmethod
    def _state_cost(state: tuple[str, ...], units: list[dict[str, Any]]) -> float:
        weights = {"local": 0.0, "abstract": 0.35, "obfuscate": 0.55, "retain": 1.0}
        risk_mass = sum(max(0.0, min(1.0, float(unit.get("privacy_risk", 0.0) or 0.0))) for unit in units)
        if risk_mass <= 0.0:
            risk_mass = 1.0
        return sum(
            weights[action] * max(0.0, min(1.0, float(unit.get("privacy_risk", 0.0) or 0.0)))
            for action, unit in zip(state, units)
        ) / risk_mass

    def _build_policy(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        state: tuple[str, ...],
    ) -> AllocationPolicy:
        del task
        allocated_units: list[AllocatedInformationUnit] = []
        for unit, action_value in zip(units, state):
            unit_id = self._unit_id(unit)
            action = InformationAction(action_value)
            candidate = self._candidate_for_action(candidates.get(unit_id, []), action)
            if candidate is None:
                result = transform_information_unit(unit, action.value)
                content = result.content
                visible = result.visible_to_cloud
                transform_metadata = result.metadata
            else:
                content = candidate.transformed_content
                visible = candidate.visible_to_cloud
                transform_metadata = candidate.metadata.get("transform", {})
            allocated_units.append(
                AllocatedInformationUnit(
                    unit_id=unit_id,
                    raw_content=str(unit.get("raw_content", unit.get("text", ""))),
                    semantic_category=self._category(unit),
                    privacy_risk=float(unit.get("privacy_risk", 0.0) or 0.0),
                    task_dependency=float(unit.get("task_dependency", unit.get("dependency", 0.0)) or 0.0),
                    action=action,
                    transformed_content=content,
                    visible_to_cloud=visible,
                    span=unit.get("span"),
                    metadata={
                        "source_unit": dict(unit),
                        "transform": transform_metadata,
                        "search_action": action.value,
                    },
                )
            )
        return AllocationPolicy(
            name="operationalize_priority_queue_policy",
            allocated_units=allocated_units,
            metadata={"policy_type": "utility_constrained_priority_queue"},
        )

    @staticmethod
    def _candidate_for_action(candidates: list[ActionCandidate], action: InformationAction) -> ActionCandidate | None:
        for candidate in candidates:
            if candidate.action == action:
                return candidate
        return None

    @staticmethod
    def _state_map(units: list[dict[str, Any]], state: tuple[str, ...]) -> dict[str, str]:
        return {
            str(unit.get("id", unit.get("uid", ""))): action
            for unit, action in zip(units, state)
        }
