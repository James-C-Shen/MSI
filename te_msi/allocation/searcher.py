"""Constrained action search interfaces and bootstrap policy."""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Callable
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

    def __init__(self, max_evaluations: int | None = 128, candidate_top_k: int = 1) -> None:
        if max_evaluations is not None and max_evaluations < 1:
            raise ValueError("max_evaluations must be positive")
        if candidate_top_k < 1:
            raise ValueError("candidate_top_k must be positive")
        self.max_evaluations = int(max_evaluations) if max_evaluations is not None else None
        self.candidate_top_k = int(candidate_top_k)

    def search(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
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
        prepared: dict[tuple[str, ...], tuple[AllocationPolicy, Any]] = {}

        def prepare_state(state: tuple[str, ...]) -> tuple[AllocationPolicy, Any]:
            cached = prepared.get(state)
            if cached is not None:
                return cached
            policy = self._build_policy(task, units, candidates, state)
            observation = CloudObservationBuilder().build(task, policy.allocated_units)
            policy.exposure = exposure_estimator.estimate(observation, policy)
            prepared[state] = (policy, observation)
            return policy, observation

        initial_policy, _ = prepare_state(initial)
        heapq.heappush(queue, (float(initial_policy.exposure.total_exposure), 0, next(counter), initial))
        visited: set[tuple[str, ...]] = set()
        evaluations: list[dict[str, Any]] = []
        best: tuple[float, float, AllocationPolicy] | None = None
        satisfied_policy: AllocationPolicy | None = None
        feasible_candidates: list[tuple[AllocationPolicy, Any, tuple[str, ...]]] = []

        while queue and (
            self.max_evaluations is None or len(evaluations) < self.max_evaluations
        ):
            _, steps, _, state = heapq.heappop(queue)
            if state in visited:
                continue
            visited.add(state)
            policy, observation = prepare_state(state)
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
            if progress_callback is not None:
                progress_callback(
                    {
                        "evaluations": len(evaluations),
                        "exposure_evaluations": len(prepared),
                        "utility": utility,
                        "exposure": exposure,
                        "utility_constraint_satisfied": utility >= float(utility_threshold),
                    }
                )
            if best is None or (utility, -exposure) > (best[0], -best[1]):
                best = (utility, exposure, policy)
            if utility >= float(utility_threshold):
                if satisfied_policy is None:
                    satisfied_policy = policy
                feasible_candidates.append((policy, observation, state))
                # The original search returns at the first feasible state.
                # A larger candidate_top_k deliberately keeps searching so a
                # later Audit-TIE stage can rerank several Fast-TIE-feasible
                # states.
                if len(feasible_candidates) >= self.candidate_top_k:
                    break

            for index, unit in enumerate(units):
                ladder = ladders[self._unit_id(unit)]
                current_index = ladder.index(state[index])
                if current_index + 1 >= len(ladder):
                    continue
                next_state = list(state)
                next_state[index] = ladder[current_index + 1]
                next_state_tuple = tuple(next_state)
                if next_state_tuple in visited or next_state_tuple in prepared:
                    continue
                next_policy, _ = prepare_state(next_state_tuple)
                priority = float(next_policy.exposure.total_exposure)
                heapq.heappush(queue, (priority, steps + 1, next(counter), next_state_tuple))

        if feasible_candidates:
            selected = min(
                enumerate(feasible_candidates, start=1),
                key=lambda item: (
                    float(item[1][0].exposure.total_exposure),
                    -float(item[1][0].utility.utility),
                    item[0],
                ),
            )[1][0]
        else:
            selected = satisfied_policy or (
                best[2] if best is not None else self._build_policy(task, units, candidates, initial)
            )
        candidate_snapshots: list[dict[str, Any]] = []
        ranked_candidates = sorted(
            enumerate(feasible_candidates, start=1),
            key=lambda item: (
                float(item[1][0].exposure.total_exposure),
                -float(item[1][0].utility.utility),
                item[0],
            ),
        )
        for fast_tie_rank, (discovery_rank, candidate) in enumerate(ranked_candidates, start=1):
            candidate_policy, candidate_observation, candidate_state = candidate
            allocation = candidate_policy.to_dict()
            candidate_metadata = dict(allocation.get("metadata") or {})
            candidate_metadata.pop("fast_tie_candidates", None)
            allocation["metadata"] = candidate_metadata
            exposure_details = candidate_policy.exposure.details if candidate_policy.exposure else {}
            utility_details = candidate_policy.utility.details if candidate_policy.utility else {}
            candidate_snapshots.append(
                {
                    "fast_tie_rank": fast_tie_rank,
                    "feasible_discovery_rank": discovery_rank,
                    "state": self._state_map(units, candidate_state),
                    "allocation_policy": allocation,
                    "cloud_observation": candidate_observation.to_dict(),
                    "minimal_cloud_request": exposure_details.get("minimal_cloud_request"),
                    "cloud_response": utility_details.get("cloud_response", ""),
                    "final_response": utility_details.get("final_response", ""),
                    "fast_tie": exposure_details.get("fast_tie"),
                    "utility": utility_details.get("evaluation"),
                }
            )
        selected.metadata.update(
            {
                "search_algorithm": "operationalize_priority_queue_v1",
                "utility_threshold": float(utility_threshold),
                "utility_constraint_satisfied": bool(
                    selected.utility is not None and selected.utility.utility >= float(utility_threshold)
                ),
                "max_evaluations": self.max_evaluations,
                "candidate_top_k": self.candidate_top_k,
                "fast_tie_candidate_count": len(candidate_snapshots),
                "fast_tie_candidates": candidate_snapshots,
                "candidate_rank_semantics": {
                    "fast_tie_rank": "ascending_fast_tie_total_exposure_then_descending_utility",
                    "feasible_discovery_rank": "priority_queue_feasible_state_discovery_order",
                },
                "evaluations": len(evaluations),
                "exposure_evaluations": len(prepared),
                "visited_states": len(visited),
                "queue_priority": "actual_exposure_estimator",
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

    def exhaustive_best(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
        max_states: int = 256,
    ) -> dict[str, Any]:
        """Enumerate a small action space to measure heuristic optimality.

        This is intentionally bounded and is used as an evaluation oracle for
        small IU sets. It does not replace the priority queue for production
        search.
        """
        ladders = [self._action_ladder(unit) for unit in units]
        total_states = math.prod(len(ladder) for ladder in ladders)
        complete = total_states <= max_states
        best_feasible: tuple[float, float, AllocationPolicy] | None = None
        best_any: tuple[float, float, AllocationPolicy] | None = None
        evaluated = 0
        for state in itertools.islice(itertools.product(*ladders), max_states):
            policy = self._build_policy(task, units, candidates, tuple(state))
            observation = CloudObservationBuilder().build(task, policy.allocated_units)
            policy.exposure = exposure_estimator.estimate(observation, policy)
            policy.utility = utility_estimator.estimate(observation, policy)
            exposure = float(policy.exposure.total_exposure)
            utility = float(policy.utility.utility)
            evaluated += 1
            if best_any is None or (utility, -exposure) > (best_any[0], -best_any[1]):
                best_any = (utility, exposure, policy)
            if utility >= float(utility_threshold) and (
                best_feasible is None
                or (exposure, -utility) < (best_feasible[0], -best_feasible[1])
            ):
                best_feasible = (exposure, utility, policy)
        selected = best_feasible[2] if best_feasible is not None else best_any[2] if best_any is not None else None
        return {
            "policy": selected,
            "complete": complete,
            "total_states": total_states,
            "evaluated_states": evaluated,
            "feasible": best_feasible is not None,
            "optimal_exposure": best_feasible[0] if best_feasible is not None else None,
            "optimal_utility": best_feasible[1] if best_feasible is not None else best_any[0] if best_any is not None else None,
        }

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
        role = str(unit.get("role", "") or "")
        if category == "prompt_context":
            return ladder[-1]
        if category == "holding_slot" or role == "target_slot":
            return "retain" if "retain" in ladder else ladder[-1]
        if category == "task_goal" or role == "task_goal":
            if "abstract" in ladder:
                return "abstract"
            return ladder[-1]
        if dependency >= 0.70:
            if "abstract" in ladder:
                return "abstract"
            return ladder[-1]
        if dependency >= 0.35 and "obfuscate" in ladder:
            return "obfuscate"
        return ladder[0]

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
