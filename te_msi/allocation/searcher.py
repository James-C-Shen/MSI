"""Constrained action search interfaces for TE-MSI."""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Callable
from typing import Any

from te_msi.categories import normalize_semantic_category, summarize_category_normalization
from te_msi.allocation.actions import (
    InformationAction,
    LOCAL_ABSTRACT_DISCLOSE,
    LOCAL_OBFUSCATE_DISCLOSE,
    action_branch_for_unit,
)
from te_msi.allocation.cloud_observation import (
    BaseCloudBoundaryMaterializer,
    MinimalCloudBoundaryMaterializer,
)
from te_msi.allocation.exposure_estimator import BaseExposureEstimator
from te_msi.allocation.schemas import (
    ActionCandidate,
    AllocatedInformationUnit,
    AllocationPolicy,
    MSISearchOutcome,
    MSIStatus,
)
from te_msi.allocation.transforms import transform_information_unit
from te_msi.allocation.utility_estimator import BaseUtilityEstimator
from te_msi.pipeline.request_emission import RequestArtifactValidationError


IDENTITY_CATEGORIES = {
    "person_name", "phone_number", "email_address", "id_doc",
    "account_number", "address", "username",
}


# Each IU belongs to exactly one branch. ``disclose`` is the canonical
# serialization of the terminal Disclose action.
ABSTRACT_ACTION_BRANCH = tuple(action.value for action in LOCAL_ABSTRACT_DISCLOSE)
OBFUSCATE_ACTION_BRANCH = tuple(action.value for action in LOCAL_OBFUSCATE_DISCLOSE)
ACTION_STATE_SPACE = (ABSTRACT_ACTION_BRANCH, OBFUSCATE_ACTION_BRANCH)

# Deprecated compatibility aliases for callers that assumed one global ladder.
# Non-numeric IUs use this branch; runtime code must call
# ``_action_expansion_order`` for the unit-specific branch.
ACTION_EXPANSION_ORDER = ABSTRACT_ACTION_BRANCH
ACTION_LADDER = ACTION_EXPANSION_ORDER

NEIGHBOR_MODES = frozenset({"ordered_forward"})
INITIAL_ACTION_STRATEGIES = frozenset({"privacy_first"})
TRANSFORMED_ACTIONS = frozenset({"abstract", "obfuscate"})


def _materialize_boundary(
    *,
    task: dict[str, Any],
    policy: AllocationPolicy,
    exposure_estimator: BaseExposureEstimator,
    default_materializer: BaseCloudBoundaryMaterializer,
) -> tuple[Any, Any]:
    materialize = getattr(exposure_estimator, "materialize_boundary", None)
    if callable(materialize):
        return materialize(task, policy)
    return default_materializer.materialize(task=task, policy=policy)


def _communication_cost(policy: AllocationPolicy) -> float:
    details = policy.exposure.details if policy.exposure and isinstance(policy.exposure.details, dict) else {}
    explicit = details.get("communication_cost")
    if explicit is not None:
        return float(explicit)
    request = details.get("minimal_cloud_request")
    return float(len(request)) if isinstance(request, str) else math.inf


def msi_policy_selection_key(
    policy: AllocationPolicy,
    state: tuple[str, ...] | None = None,
) -> tuple[Any, ...]:
    """Order feasible policies by TIE first; support size is only a tie-break."""
    if policy.exposure is None:
        raise ValueError("MSI policy selection requires exposure")
    utility = float(policy.utility.utility) if policy.utility is not None else -math.inf
    canonical_state = state or tuple(
        policy.action_map[unit_id].value for unit_id in sorted(policy.action_map)
    )
    return (
        float(policy.exposure.total_exposure),
        _communication_cost(policy),
        policy.support_size,
        -utility,
        tuple(canonical_state),
    )


def _fallback_selection_key(
    policy: AllocationPolicy,
    state: tuple[str, ...] | None = None,
) -> tuple[Any, ...]:
    utility = float(policy.utility.utility) if policy.utility is not None else -math.inf
    exposure = float(policy.exposure.total_exposure) if policy.exposure is not None else math.inf
    canonical_state = state or tuple(
        policy.action_map[unit_id].value for unit_id in sorted(policy.action_map)
    )
    return (-utility, exposure, policy.support_size, tuple(canonical_state))


class BaseConstrainedActionSearcher:
    def search_outcome(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
        **kwargs: Any,
    ) -> MSISearchOutcome:
        raise NotImplementedError

    def search(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
        **kwargs: Any,
    ) -> AllocationPolicy:
        return self.search_outcome(
            task=task,
            units=units,
            candidates=candidates,
            exposure_estimator=exposure_estimator,
            utility_estimator=utility_estimator,
            utility_threshold=utility_threshold,
            **kwargs,
        ).selected_policy


class OperationalizePriorityQueueSearcher(BaseConstrainedActionSearcher):
    """Utility-constrained priority-queue search adapted from the baseline.

    Every IU starts at Local and follows exactly one three-state branch:
    non-numeric IUs use Local -> Abstract -> Disclose; numeric IUs use
    Local -> Obfuscate -> Disclose. A state is an action assignment for all
    information units. Queue priority always comes from actual Fast-TIE
    exposure; action position does not imply monotonic exposure.
    """

    def __init__(
        self,
        max_evaluations: int | None = 128,
        neighbor_mode: str = "ordered_forward",
        initial_action_strategy: str = "privacy_first",
        max_generated_states: int | None = None,
        boundary_materializer: BaseCloudBoundaryMaterializer | None = None,
    ) -> None:
        if max_evaluations is not None and max_evaluations < 1:
            raise ValueError("max_evaluations must be positive")
        if neighbor_mode not in NEIGHBOR_MODES:
            raise ValueError(
                f"neighbor_mode must be one of {sorted(NEIGHBOR_MODES)}"
            )
        if initial_action_strategy not in INITIAL_ACTION_STRATEGIES:
            raise ValueError(
                "initial_action_strategy must be one of "
                f"{sorted(INITIAL_ACTION_STRATEGIES)}"
            )
        if max_generated_states is not None and max_generated_states < 1:
            raise ValueError("max_generated_states must be positive")
        self.max_evaluations = int(max_evaluations) if max_evaluations is not None else None
        self.neighbor_mode = neighbor_mode
        self.initial_action_strategy = initial_action_strategy
        self.max_generated_states = (
            int(max_generated_states) if max_generated_states is not None else None
        )
        self.boundary_materializer = boundary_materializer or MinimalCloudBoundaryMaterializer()

    def search_outcome(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> MSISearchOutcome:
        action_orders = {
            self._unit_id(unit): self._action_expansion_order(unit)
            for unit in units
        }
        unit_action_orders = tuple(
            action_orders[self._unit_id(unit)] for unit in units
        )
        decision_groups = self._entity_decision_groups(units, unit_action_orders)
        from te_msi.allocation.initialization import select_nonlocal_candidates

        selected = select_nonlocal_candidates(units, decision_groups=decision_groups)
        initial_actions = [
            order[1] if index in selected else order[0]
            for index, order in enumerate(unit_action_orders)
        ]
        initial = tuple(initial_actions)
        queue: list[tuple[float, int, int, tuple[str, ...]]] = []
        counter = itertools.count()
        prepared: dict[tuple[str, ...], tuple[AllocationPolicy, Any]] = {}
        utility_cache: dict[tuple[str, ...], Any] = {}
        state_origins: dict[tuple[str, ...], dict[str, Any]] = {}
        boundary_rejected_states: set[tuple[str, ...]] = set()
        boundary_rejections: list[dict[str, Any]] = []

        def generated_state_count() -> int:
            """Return unique action maps attempted at the cloud boundary.

            A boundary-invalid state is still an attempted search state. In
            overlap-heavy prompts, excluding rejected states from the limit can
            otherwise leave ``max_generated_states`` effectively unbounded.
            """
            return len(prepared) + len(boundary_rejected_states)

        def generation_budget_reached() -> bool:
            return (
                self.max_generated_states is not None
                and generated_state_count() >= self.max_generated_states
            )

        def reject_boundary_state(
            state: tuple[str, ...],
            exc: RequestArtifactValidationError,
            *,
            parent_state: tuple[str, ...] | None = None,
            transition: tuple[int, str, str] | None = None,
        ) -> None:
            boundary_rejected_states.add(state)
            record: dict[str, Any] = {
                "state": self._state_map(units, state),
                "error_type": type(exc).__name__,
                "reason": str(exc),
            }
            if parent_state is not None:
                record["parent_state"] = self._state_map(units, parent_state)
            if transition is not None:
                index, old_action, new_action = transition
                record.update(
                    {
                        "changed_unit_id": self._unit_id(units[index]),
                        "old_action": old_action,
                        "new_action": new_action,
                    }
                )
            boundary_rejections.append(record)

        def prepare_state(state: tuple[str, ...]) -> tuple[AllocationPolicy, Any]:
            cached = prepared.get(state)
            if cached is not None:
                return cached
            policy = self._build_policy(task, units, candidates, state)
            _, observation = _materialize_boundary(
                task=task,
                policy=policy,
                exposure_estimator=exposure_estimator,
                default_materializer=self.boundary_materializer,
            )
            policy.exposure = exposure_estimator.estimate(observation, policy)
            prepared[state] = (policy, observation)
            return policy, observation

        def evaluate_utility(state: tuple[str, ...], policy: AllocationPolicy, observation: Any) -> Any:
            cached = utility_cache.get(state)
            if cached is None:
                cached = utility_estimator.estimate(observation, policy)
                utility_cache[state] = cached
            policy.utility = cached
            return cached

        initial_state_materializable = True
        search_seed_states: list[tuple[str, ...]] = []
        generation_budget_exhausted = False
        try:
            initial_policy, _ = prepare_state(initial)
            heapq.heappush(
                queue,
                (float(initial_policy.exposure.total_exposure), 0, next(counter), initial),
            )
            search_seed_states.append(initial)
        except RequestArtifactValidationError as exc:
            initial_state_materializable = False
            reject_boundary_state(initial, exc)

            # Find the nearest materializable action frontier. Boundary-invalid
            # states are traversed structurally but are never evaluated for
            # exposure or utility and never enter the priority queue.
            frontier: list[tuple[tuple[str, ...], int]] = [(initial, 0)]
            seed_seen = {initial}
            ordered_action_values = tuple(
                action_orders[self._unit_id(unit)] for unit in units
            )
            while frontier and not search_seed_states:
                next_frontier: list[tuple[tuple[str, ...], int]] = []
                for parent_state, parent_steps in frontier:
                    for candidate_state, index, old_action, new_action in self._generate_neighbors(
                        parent_state,
                        ordered_action_values,
                        decision_groups,
                    ):
                        if candidate_state in seed_seen:
                            continue
                        if generation_budget_reached():
                            generation_budget_exhausted = True
                            break
                        seed_seen.add(candidate_state)
                        transition = (index, old_action, new_action)
                        try:
                            candidate_policy, _ = prepare_state(candidate_state)
                        except RequestArtifactValidationError as candidate_exc:
                            reject_boundary_state(
                                candidate_state,
                                candidate_exc,
                                parent_state=parent_state,
                                transition=transition,
                            )
                            next_frontier.append((candidate_state, parent_steps + 1))
                            continue
                        state_origins[candidate_state] = {
                            "parent_state": self._state_map(units, parent_state),
                            "changed_unit_id": self._unit_id(units[index]),
                            "old_action": old_action,
                            "new_action": new_action,
                            "transition_type": self._transition_type(old_action, new_action),
                            "seeded_after_boundary_rejection": True,
                        }
                        heapq.heappush(
                            queue,
                            (
                                float(candidate_policy.exposure.total_exposure),
                                parent_steps + 1,
                                next(counter),
                                candidate_state,
                            ),
                        )
                        search_seed_states.append(candidate_state)
                    if generation_budget_exhausted:
                        break
                if generation_budget_exhausted:
                    break
                frontier = next_frontier
            if not search_seed_states:
                budget_detail = (
                    f" before reaching a materializable seed (max_generated_states="
                    f"{self.max_generated_states})"
                    if generation_budget_exhausted
                    else ""
                )
                raise RequestArtifactValidationError(
                    "No materializable action state is reachable from the initial policy"
                    f"{budget_detail}"
                ) from exc
        visited: set[tuple[str, ...]] = set()
        evaluations: list[dict[str, Any]] = []
        evaluated_candidates: list[tuple[AllocationPolicy, Any, tuple[str, ...]]] = []
        feasible_candidates: list[tuple[AllocationPolicy, Any, tuple[str, ...]]] = []
        search_terminated_reason = "queue_exhausted"

        while queue and (
            self.max_evaluations is None or len(evaluations) < self.max_evaluations
        ):
            _, steps, _, state = heapq.heappop(queue)
            if state in visited:
                continue
            visited.add(state)
            policy, observation = prepare_state(state)
            evaluate_utility(state, policy, observation)
            utility = float(policy.utility.utility)
            exposure = float(policy.exposure.total_exposure)
            end_task_utility = policy.has_end_task_utility
            formally_feasible = end_task_utility and policy.satisfies_utility(utility_threshold)
            evaluated_candidates.append((policy, observation, state))
            trace_item: dict[str, Any] = {
                "state": self._state_map(units, state),
                "utility": utility,
                "exposure": exposure,
                "utility_constraint_satisfied": formally_feasible,
                "is_end_task_utility": end_task_utility,
            }
            origin = state_origins.get(state)
            if origin is not None:
                trace_item.update(origin)
            fast_tie_details = (
                policy.exposure.details.get("fast_tie")
                if policy.exposure is not None
                and isinstance(policy.exposure.details, dict)
                else None
            )
            if isinstance(fast_tie_details, dict):
                direct_visibility_by_unit = {
                    str(unit.get("unit_id")): float(unit["direct_visibility"])
                    for unit in fast_tie_details.get("unit_exposures", [])
                    if isinstance(unit, dict)
                    and unit.get("unit_id") is not None
                    and unit.get("direct_visibility") is not None
                }
                if direct_visibility_by_unit:
                    trace_item["direct_visibility_by_unit"] = direct_visibility_by_unit
            evaluations.append(trace_item)
            if progress_callback is not None:
                progress_callback(
                    {
                        "evaluations": len(evaluations),
                        "exposure_evaluations": len(prepared),
                        "utility": utility,
                        "exposure": exposure,
                        "utility_constraint_satisfied": formally_feasible,
                    }
                )
            if formally_feasible:
                feasible_candidates.append((policy, observation, state))
                search_terminated_reason = "first_feasible"
                break

            ordered_action_values = tuple(
                action_orders[self._unit_id(unit)] for unit in units
            )
            for next_state_tuple, index, old_action, new_action in self._generate_neighbors(
                state,
                ordered_action_values,
                decision_groups,
            ):
                if (
                    next_state_tuple in visited
                    or next_state_tuple in prepared
                    or next_state_tuple in boundary_rejected_states
                ):
                    continue
                if generation_budget_reached():
                    generation_budget_exhausted = True
                    break
                try:
                    next_policy, _ = prepare_state(next_state_tuple)
                except RequestArtifactValidationError as exc:
                    # Some independently assigned actions cannot coexist at a
                    # single source span. For example, disclosing a parent span
                    # verbatim while keeping a nested child LOCAL is impossible
                    # to materialize without either violating DISCLOSE semantics
                    # or leaking the LOCAL value. Such a state is outside the
                    # valid cloud-request search space, not a fatal run error.
                    reject_boundary_state(
                        next_state_tuple,
                        exc,
                        parent_state=state,
                        transition=(index, old_action, new_action),
                    )
                    if generation_budget_reached():
                        generation_budget_exhausted = True
                        break
                    continue
                priority = float(next_policy.exposure.total_exposure)
                state_origins[next_state_tuple] = {
                    "parent_state": self._state_map(units, state),
                    "parent_exposure": exposure,
                    "changed_unit_id": self._unit_id(units[index]),
                    "old_action": old_action,
                    "new_action": new_action,
                    "transition_type": self._transition_type(old_action, new_action),
                }
                heapq.heappush(queue, (priority, steps + 1, next(counter), next_state_tuple))

            if (
                generation_budget_exhausted
                and search_terminated_reason == "queue_exhausted"
            ):
                search_terminated_reason = "max_generated_states_reached"

        if (
            search_terminated_reason == "queue_exhausted"
            and queue
            and self.max_evaluations is not None
            and len(evaluations) >= self.max_evaluations
        ):
            search_terminated_reason = "max_evaluations_reached"

        ranked_feasible = sorted(
            feasible_candidates,
            key=lambda item: msi_policy_selection_key(item[0], item[2]),
        )
        end_task_candidates = [item for item in evaluated_candidates if item[0].has_end_task_utility]
        fallback_pool = end_task_candidates or evaluated_candidates
        if ranked_feasible:
            selected = ranked_feasible[0][0]
        elif fallback_pool:
            selected = min(
                fallback_pool,
                key=lambda item: _fallback_selection_key(item[0], item[2]),
            )[0]
        else:
            selected = self._build_policy(task, units, candidates, initial)
        search_prepared_count = len(prepared)
        selected.metadata.update(
            {
                "search_algorithm": "operationalize_priority_queue_v1",
                "utility_threshold": float(utility_threshold),
                "utility_constraint_satisfied": bool(
                    selected.has_end_task_utility and selected.satisfies_utility(utility_threshold)
                ),
                "max_evaluations": self.max_evaluations,
                "max_generated_states": self.max_generated_states,
                "candidate_rank_semantics": {
                    "fast_tie_rank": "ascending_fast_tie_total_exposure_then_descending_utility",
                    "feasible_discovery_rank": "priority_queue_feasible_state_discovery_order",
                },
                "evaluations": len(evaluations),
                "exposure_evaluations": search_prepared_count,
                "visited_states": len(visited),
                "generated_states": generated_state_count(),
                "materialized_states": search_prepared_count,
                "boundary_rejected_states": len(boundary_rejected_states),
                "boundary_rejections": boundary_rejections,
                "initial_state_materializable": initial_state_materializable,
                "search_seed_states": [
                    self._state_map(units, state) for state in search_seed_states
                ],
                "queue_priority": "actual_exposure_estimator",
                "neighbor_mode": self.neighbor_mode,
                "initial_action_strategy": self.initial_action_strategy,
                "action_state_space": [list(branch) for branch in ACTION_STATE_SPACE],
                "action_expansion_orders": {
                    unit_id: list(order) for unit_id, order in action_orders.items()
                },
                "entity_decision_group_count": len(decision_groups),
                "grouped_mention_count": sum(
                    len(group) for group in decision_groups if len(group) > 1
                ),
                "entity_grouped_action_search": True,
                "assumes_monotonic_exposure": False,
                "optimality_guarantee": False,
                "msi_definition": "action_conditioned_minimum_exposure_v1",
                "selection_rule": "minimum_tie_among_evaluated_feasible_policies",
                "search_space_complete": False,
                "global_optimality_guarantee": False,
                "minimum_refers_to": "tie",
                "support_size_is_only_tiebreaker": True,
                "search_terminated_reason": search_terminated_reason,
                "category_normalization_summary": summarize_category_normalization(units),
                "initial_action_map": self._state_map(units, initial),
                "final_action_map": self._state_map(
                    units,
                    tuple(unit.action.value for unit in selected.allocated_units),
                ),
                "search_trace": evaluations,
            }
        )
        if ranked_feasible:
            status = MSIStatus.APPROXIMATE
            msi_policy = selected
            fallback_policy = None
            scope = "evaluated_feasible_states"
        elif end_task_candidates:
            status = MSIStatus.INFEASIBLE
            msi_policy = None
            fallback_policy = selected
            scope = "evaluated_states"
        else:
            status = MSIStatus.UNEVALUATED
            msi_policy = None
            fallback_policy = selected
            scope = "utility_not_end_task"
        return MSISearchOutcome(
            selected_policy=selected,
            msi_policy=msi_policy,
            fallback_policy=fallback_policy,
            status=status,
            utility_threshold=float(utility_threshold),
            evaluated_states=len(evaluations),
            evaluated_feasible_states=len(ranked_feasible),
            search_complete=False,
            optimality_guarantee=False,
            optimality_scope=scope,
            metadata={
                "msi_definition": "action_conditioned_minimum_exposure_v1",
                "selection_rule": "minimum_tie_among_evaluated_feasible_policies",
                "global_constraint_infeasibility_proven": False,
                "search_terminated_reason": search_terminated_reason,
                "boundary_rejected_states": len(boundary_rejected_states),
            },
        )

    @staticmethod
    def _unit_id(unit: dict[str, Any]) -> str:
        return str(unit.get("id", unit.get("uid", "")))

    @staticmethod
    def _category(unit: dict[str, Any]) -> str:
        return normalize_semantic_category(
            unit.get("semantic_category", unit.get("category", unit.get("label", "unknown"))),
            text=str(unit.get("raw_content", unit.get("text", "")) or ""),
        )

    def _action_expansion_order(self, unit: dict[str, Any]) -> tuple[str, ...]:
        return tuple(action.value for action in action_branch_for_unit(unit))

    def _generate_neighbors(
        self,
        state: tuple[str, ...],
        action_orders: tuple[tuple[str, ...], ...],
        decision_groups: tuple[tuple[int, ...], ...] | None = None,
    ) -> list[tuple[tuple[str, ...], int, str, str]]:
        """Generate unique action changes, binding mentions of one entity."""

        neighbors: list[tuple[tuple[str, ...], int, str, str]] = []
        seen: set[tuple[str, ...]] = set()
        groups = decision_groups or tuple((index,) for index in range(len(state)))
        for group in groups:
            index = group[0]
            action_order = action_orders[index]
            current_action = state[index]
            if any(state[member] != current_action for member in group):
                raise ValueError("Entity-grouped search state contains inconsistent mention actions")
            if current_action not in action_order:
                raise ValueError(
                    f"Current action {current_action!r} is absent from its expansion order"
                )
            current_index = action_order.index(current_action)
            candidate_actions = action_order[current_index + 1:current_index + 2]
            for candidate_action in candidate_actions:
                next_state = list(state)
                for member in group:
                    next_state[member] = candidate_action
                next_state_tuple = tuple(next_state)
                if next_state_tuple == state or next_state_tuple in seen:
                    continue
                seen.add(next_state_tuple)
                neighbors.append(
                    (next_state_tuple, index, current_action, candidate_action)
                )
        return neighbors

    @staticmethod
    def _entity_decision_groups(
        units: list[dict[str, Any]],
        action_orders: tuple[tuple[str, ...], ...],
    ) -> tuple[tuple[int, ...], ...]:
        """Group exact repeated mentions when their candidate spaces agree."""

        buckets: dict[str, list[int]] = {}
        order: list[str] = []
        for index, unit in enumerate(units):
            group_id = str(unit.get("entity_group_id") or "").strip()
            key = f"entity:{group_id}" if group_id else f"mention:{index}"
            if key not in buckets:
                buckets[key] = []
                order.append(key)
            buckets[key].append(index)

        groups: list[tuple[int, ...]] = []
        for key in order:
            members = tuple(buckets[key])
            if len(members) > 1 and any(
                action_orders[index] != action_orders[members[0]] for index in members[1:]
            ):
                groups.extend((index,) for index in members)
            else:
                groups.append(members)
        return tuple(groups)

    @staticmethod
    def _transition_type(old_action: str, new_action: str) -> str:
        if old_action == new_action:
            return "same"
        if new_action == "disclose":
            return "to_disclose"
        if old_action == "disclose":
            return "from_disclose"
        if old_action == "local" and new_action in TRANSFORMED_ACTIONS:
            return "local_to_transformed"
        if old_action in TRANSFORMED_ACTIONS and new_action == "local":
            return "transformed_to_local"
        if old_action in TRANSFORMED_ACTIONS and new_action in TRANSFORMED_ACTIONS:
            return "between_transforms"
        return "unknown"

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
                    mention_id=str(unit.get("mention_id") or unit_id),
                    entity_group_id=str(unit.get("entity_group_id") or unit_id),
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
