"""Constrained action search interfaces and bootstrap policy."""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Callable
from typing import Any

from te_msi.categories import normalize_semantic_category, summarize_category_normalization
from te_msi.allocation.actions import InformationAction
from te_msi.allocation.cloud_observation import CloudObservationBuilder
from te_msi.allocation.exposure_estimator import BaseExposureEstimator
from te_msi.allocation.schemas import ActionCandidate, AllocatedInformationUnit, AllocationPolicy
from te_msi.allocation.transforms import transform_information_unit
from te_msi.allocation.utility_estimator import BaseUtilityEstimator


IDENTITY_CATEGORIES = {
    "person_name", "phone_number", "email_address", "id_doc",
    "account_number", "address", "username",
}


# Search expansion order only. It does not define a total privacy ordering.
# In particular, ABSTRACT and OBFUSCATE may have either ordering depending on
# category, transform strategy, and transformed content.
ACTION_EXPANSION_ORDER = ("local", "obfuscate", "abstract", "retain")

# Deprecated compatibility alias. New code must use ACTION_EXPANSION_ORDER and
# must not infer exposure from an action's position in this tuple.
ACTION_LADDER = ACTION_EXPANSION_ORDER

NEIGHBOR_MODES = frozenset({"ordered_forward", "all_actions"})
SEARCH_STRATEGIES = frozenset({"priority_queue", "beam"})
TRANSFORMED_ACTIONS = frozenset({"abstract", "obfuscate"})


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
        category = normalize_semantic_category(
            unit.get("semantic_category", unit.get("category", unit.get("label", "unknown"))),
            text=str(unit.get("raw_content", unit.get("text", "")) or ""),
        )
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
    an action assignment for all information units. By default, neighboring
    states move one unit to the next action in a heuristic expansion order.
    Queue priority always comes from actual Fast-TIE exposure; action position
    does not imply monotonic exposure.
    """

    def __init__(
        self,
        max_evaluations: int | None = 128,
        candidate_top_k: int = 1,
        neighbor_mode: str = "ordered_forward",
        max_generated_states: int | None = None,
        evaluate_all_retain_anchor: bool = False,
        search_strategy: str = "priority_queue",
        beam_width: int = 4,
    ) -> None:
        if max_evaluations is not None and max_evaluations < 1:
            raise ValueError("max_evaluations must be positive")
        if candidate_top_k < 1:
            raise ValueError("candidate_top_k must be positive")
        if neighbor_mode not in NEIGHBOR_MODES:
            raise ValueError(
                f"neighbor_mode must be one of {sorted(NEIGHBOR_MODES)}"
            )
        if max_generated_states is not None and max_generated_states < 1:
            raise ValueError("max_generated_states must be positive")
        if search_strategy not in SEARCH_STRATEGIES:
            raise ValueError(
                f"search_strategy must be one of {sorted(SEARCH_STRATEGIES)}"
            )
        if beam_width < 1:
            raise ValueError("beam_width must be positive")
        self.max_evaluations = int(max_evaluations) if max_evaluations is not None else None
        self.candidate_top_k = int(candidate_top_k)
        self.neighbor_mode = neighbor_mode
        self.max_generated_states = (
            int(max_generated_states) if max_generated_states is not None else None
        )
        self.evaluate_all_retain_anchor = bool(evaluate_all_retain_anchor)
        self.search_strategy = search_strategy
        self.beam_width = int(beam_width)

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
        if self.search_strategy != "beam":
            return self._priority_queue_search(
                task,
                units,
                candidates,
                exposure_estimator,
                utility_estimator,
                utility_threshold,
                progress_callback,
            )

        beam_result = self._beam_search(
            task,
            units,
            candidates,
            exposure_estimator,
            utility_estimator,
            utility_threshold,
            progress_callback,
        )
        if beam_result["feasible"]:
            return beam_result["policy"]

        # The fast path is intentionally conservative: if Beam Search does
        # not find a feasible state, continue with the original global
        # best-first search. Reuse estimator-level caches when available.
        beam_evaluations = int(beam_result["evaluations"])
        remaining_evaluations = self.max_evaluations
        if remaining_evaluations is not None:
            remaining_evaluations -= beam_evaluations
            if remaining_evaluations < 1:
                policy = beam_result["policy"]
                policy.metadata.update(
                    {
                        "search_strategy": "beam",
                        "beam_width": self.beam_width,
                        "beam_fallback": False,
                        "beam_fallback_reason": "evaluation_limit_exhausted",
                    }
                )
                return policy
        fallback_searcher = OperationalizePriorityQueueSearcher(
            max_evaluations=remaining_evaluations,
            candidate_top_k=self.candidate_top_k,
            neighbor_mode=self.neighbor_mode,
            max_generated_states=self.max_generated_states,
            evaluate_all_retain_anchor=self.evaluate_all_retain_anchor,
            search_strategy="priority_queue",
            beam_width=self.beam_width,
        )

        def fallback_progress(details: dict[str, Any]) -> None:
            if progress_callback is None:
                return
            adjusted = dict(details)
            adjusted["evaluations"] = int(details.get("evaluations", 0)) + beam_evaluations
            progress_callback(adjusted)

        fallback_policy = fallback_searcher._priority_queue_search(
            task,
            units,
            candidates,
            exposure_estimator,
            utility_estimator,
            utility_threshold,
            fallback_progress if progress_callback is not None else None,
        )
        beam_trace = list(beam_result.get("trace") or [])
        fallback_trace = list(fallback_policy.metadata.get("search_trace") or [])
        fallback_policy.metadata.update(
            {
                "search_algorithm": "operationalize_beam4_then_priority_queue_v1",
                "search_strategy": "beam",
                "beam_width": self.beam_width,
                "beam_fallback": True,
                "beam_fallback_reason": "no_feasible_beam_state",
                "beam_evaluations": beam_evaluations,
                "beam_generated_states": int(beam_result["generated_states"]),
                "fallback_evaluations": int(fallback_policy.metadata.get("evaluations", 0)),
                "fallback_generated_states": int(fallback_policy.metadata.get("generated_states", 0)),
                "evaluations": beam_evaluations + int(fallback_policy.metadata.get("evaluations", 0)),
                "search_trace": beam_trace + fallback_trace,
            }
        )
        return fallback_policy

    def _beam_search(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run bounded layer-wise search and return a policy plus diagnostics."""

        action_orders = {
            self._unit_id(unit): self._action_expansion_order(unit)
            for unit in units
        }
        initial = tuple(
            self._initial_action(unit, action_orders[self._unit_id(unit)])
            for unit in units
        )
        prepared: dict[tuple[str, ...], tuple[AllocationPolicy, Any]] = {}
        utility_cache: dict[tuple[str, ...], Any] = {}
        state_origins: dict[tuple[str, ...], dict[str, Any]] = {}
        discovery_counter = itertools.count()

        def prepare_state(state: tuple[str, ...]) -> tuple[AllocationPolicy, Any]:
            cached = prepared.get(state)
            if cached is not None:
                return cached
            policy = self._build_policy(task, units, candidates, state)
            observation = CloudObservationBuilder().build(task, policy.allocated_units)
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

        initial_policy, _ = prepare_state(initial)
        beam: list[tuple[str, ...]] = [initial]
        visited: set[tuple[str, ...]] = set()
        evaluations: list[dict[str, Any]] = []
        feasible_candidates: list[tuple[AllocationPolicy, Any, tuple[str, ...]]] = []
        best: tuple[float, float, AllocationPolicy] | None = None
        counter = 0

        while beam and (
            self.max_evaluations is None or len(evaluations) < self.max_evaluations
        ):
            next_candidates: list[tuple[float, int, int, tuple[str, ...]]] = []
            next_states: set[tuple[str, ...]] = set()
            for state in beam:
                if state in visited:
                    continue
                if self.max_evaluations is not None and len(evaluations) >= self.max_evaluations:
                    break
                visited.add(state)
                policy, observation = prepare_state(state)
                evaluate_utility(state, policy, observation)
                utility = float(policy.utility.utility)
                exposure = float(policy.exposure.total_exposure)
                trace_item: dict[str, Any] = {
                    "state": self._state_map(units, state),
                    "utility": utility,
                    "exposure": exposure,
                    "utility_constraint_satisfied": utility >= float(utility_threshold),
                    "beam_depth": sum(
                        action_orders[self._unit_id(unit)].index(action)
                        - action_orders[self._unit_id(unit)].index(
                            self._initial_action(unit, action_orders[self._unit_id(unit)])
                        )
                        for unit, action in zip(units, state)
                    ),
                }
                repair_trace = self._failure_aware_trace_details(policy)
                if repair_trace:
                    trace_item["failure_aware_repair"] = repair_trace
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
                            "utility_constraint_satisfied": utility >= float(utility_threshold),
                            "search_strategy": "beam",
                            "beam_width": self.beam_width,
                        }
                    )
                if best is None or (utility, -exposure) > (best[0], -best[1]):
                    best = (utility, exposure, policy)
                if utility >= float(utility_threshold):
                    feasible_candidates.append((policy, observation, state))
                    if len(feasible_candidates) >= self.candidate_top_k:
                        break

                ordered_action_values = tuple(
                    action_orders[self._unit_id(unit)] for unit in units
                )
                for next_state_tuple, index, old_action, new_action in self._generate_neighbors(
                    state,
                    ordered_action_values,
                ):
                    if next_state_tuple in visited or next_state_tuple in prepared or next_state_tuple in next_states:
                        continue
                    if (
                        self.max_generated_states is not None
                        and len(prepared) >= self.max_generated_states
                    ):
                        break
                    next_policy, _ = prepare_state(next_state_tuple)
                    next_states.add(next_state_tuple)
                    state_origins[next_state_tuple] = {
                        "parent_state": self._state_map(units, state),
                        "parent_exposure": exposure,
                        "changed_unit_id": self._unit_id(units[index]),
                        "old_action": old_action,
                        "new_action": new_action,
                        "transition_type": self._transition_type(old_action, new_action),
                        "expanded_from_repair_success": bool(repair_trace.get("repair_success", False)),
                    }
                    next_candidates.append(
                        (
                            float(next_policy.exposure.total_exposure),
                            sum(
                                action_orders[self._unit_id(unit)].index(action)
                                - action_orders[self._unit_id(unit)].index(
                                    self._initial_action(unit, action_orders[self._unit_id(unit)])
                                )
                                for unit, action in zip(units, next_state_tuple)
                            ),
                            counter,
                            next_state_tuple,
                        )
                    )
                    counter += 1
            if feasible_candidates and len(feasible_candidates) >= self.candidate_top_k:
                break
            beam = [item[3] for item in sorted(next_candidates)[: self.beam_width]]

        if feasible_candidates:
            selected = min(
                enumerate(feasible_candidates, start=1),
                key=lambda item: (
                    float(item[1][0].exposure.total_exposure),
                    -float(item[1][0].utility.utility),
                    item[0],
                ),
            )[1][0]
            feasible = True
        else:
            selected = best[2] if best is not None else initial_policy
            feasible = False

        ranked_candidates = sorted(
            enumerate(feasible_candidates, start=1),
            key=lambda item: (
                float(item[1][0].exposure.total_exposure),
                -float(item[1][0].utility.utility),
                item[0],
            ),
        )
        snapshots: list[dict[str, Any]] = []
        for rank, (discovery_rank, candidate) in enumerate(ranked_candidates, start=1):
            candidate_policy, candidate_observation, candidate_state = candidate
            allocation = candidate_policy.to_dict()
            allocation_metadata = dict(allocation.get("metadata") or {})
            allocation_metadata.pop("fast_tie_candidates", None)
            allocation["metadata"] = allocation_metadata
            exposure_details = candidate_policy.exposure.details if candidate_policy.exposure else {}
            utility_details = candidate_policy.utility.details if candidate_policy.utility else {}
            snapshots.append(
                {
                    "fast_tie_rank": rank,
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
                "search_algorithm": "operationalize_beam_v1",
                "search_strategy": "beam",
                "beam_width": self.beam_width,
                "beam_fallback": False,
                "utility_threshold": float(utility_threshold),
                "utility_constraint_satisfied": bool(
                    selected.utility is not None and selected.utility.utility >= float(utility_threshold)
                ),
                "max_evaluations": self.max_evaluations,
                "max_generated_states": self.max_generated_states,
                "candidate_top_k": self.candidate_top_k,
                "fast_tie_candidate_count": len(snapshots),
                "fast_tie_candidates": snapshots,
                "candidate_rank_semantics": {
                    "fast_tie_rank": "ascending_fast_tie_total_exposure_then_descending_utility",
                    "feasible_discovery_rank": "beam_state_discovery_order",
                },
                "evaluations": len(evaluations),
                "exposure_evaluations": len(prepared),
                "visited_states": len(visited),
                "generated_states": len(prepared),
                "queue_priority": "actual_exposure_estimator",
                "neighbor_mode": self.neighbor_mode,
                "action_expansion_order": list(ACTION_EXPANSION_ORDER),
                "action_expansion_orders": {
                    unit_id: list(order) for unit_id, order in action_orders.items()
                },
                "assumes_monotonic_exposure": False,
                "optimality_guarantee": False,
                "category_normalization_summary": summarize_category_normalization(units),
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
                "failure_aware_repair": self._failure_aware_diagnostics(utility_estimator),
            }
        )
        if self.evaluate_all_retain_anchor:
            all_retain_state = tuple("retain" for _ in units)
            anchor_was_prepared = all_retain_state in prepared
            anchor_was_utility_cached = all_retain_state in utility_cache
            diagnostics_before = self._utility_diagnostics(utility_estimator)
            anchor_metadata: dict[str, Any] = {
                "evaluate_all_retain_anchor": True,
                "all_retain_anchor_status": "pending",
                "utility_threshold": float(utility_threshold),
                "all_retain_anchor_cache_hit": anchor_was_utility_cached,
            }
            try:
                anchor_policy, anchor_observation = prepare_state(all_retain_state)
                anchor_estimate = evaluate_utility(
                    all_retain_state,
                    anchor_policy,
                    anchor_observation,
                )
                anchor_exposure = float(anchor_policy.exposure.total_exposure)
                anchor_utility = float(anchor_estimate.utility)
                anchor_feasible = anchor_utility >= float(utility_threshold)
                anchor_metadata.update(
                    {
                        "all_retain_anchor_status": "ok",
                        "all_retain_exposure": anchor_exposure,
                        "all_retain_utility": anchor_utility,
                        "all_retain_utility_passed": anchor_feasible,
                        "constraint_feasible_under_all_retain": anchor_feasible,
                        "utility_feasibility": (
                            "feasible_under_all_retain"
                            if anchor_feasible
                            else "infeasible_under_all_retain"
                        ),
                        "all_retain_anchor_exposure_cache_hit": anchor_was_prepared,
                    }
                )
            except Exception as exc:
                anchor_metadata.update(
                    {
                        "all_retain_anchor_status": "error",
                        "constraint_feasible_under_all_retain": None,
                        "utility_feasibility": "unknown_anchor_error",
                        "all_retain_anchor_error": f"{type(exc).__name__}: {exc}",
                        "all_retain_anchor_exposure_cache_hit": anchor_was_prepared,
                    }
                )
            diagnostics_after = self._utility_diagnostics(utility_estimator)
            anchor_metadata.update(
                {
                    "search_utility_evaluations": len(evaluations),
                    "anchor_utility_evaluations": int(not anchor_was_utility_cached),
                    "anchor_exposure_evaluations": int(not anchor_was_prepared),
                    "search_api_calls": diagnostics_before.get("cloud_calls"),
                    "anchor_api_calls": self._counter_delta(
                        diagnostics_before.get("cloud_calls"),
                        diagnostics_after.get("cloud_calls"),
                    ),
                    "total_api_calls": diagnostics_after.get("cloud_calls"),
                }
            )
            selected.metadata.update(anchor_metadata)
        return {
            "policy": selected,
            "feasible": feasible,
            "evaluations": len(evaluations),
            "generated_states": len(prepared),
            "trace": evaluations,
        }

    def _priority_queue_search(
        self,
        task: dict[str, Any],
        units: list[dict[str, Any]],
        candidates: dict[str, list[ActionCandidate]],
        exposure_estimator: BaseExposureEstimator,
        utility_estimator: BaseUtilityEstimator,
        utility_threshold: float,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AllocationPolicy:
        action_orders = {
            self._unit_id(unit): self._action_expansion_order(unit)
            for unit in units
        }
        initial = tuple(
            self._initial_action(unit, action_orders[self._unit_id(unit)])
            for unit in units
        )
        queue: list[tuple[float, int, int, tuple[str, ...]]] = []
        counter = itertools.count()
        prepared: dict[tuple[str, ...], tuple[AllocationPolicy, Any]] = {}
        utility_cache: dict[tuple[str, ...], Any] = {}
        state_origins: dict[tuple[str, ...], dict[str, Any]] = {}
        utility_diagnostics_start = self._utility_diagnostics(utility_estimator)

        def prepare_state(state: tuple[str, ...]) -> tuple[AllocationPolicy, Any]:
            cached = prepared.get(state)
            if cached is not None:
                return cached
            policy = self._build_policy(task, units, candidates, state)
            observation = CloudObservationBuilder().build(task, policy.allocated_units)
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
            evaluate_utility(state, policy, observation)
            utility = float(policy.utility.utility)
            exposure = float(policy.exposure.total_exposure)
            trace_item: dict[str, Any] = {
                "state": self._state_map(units, state),
                "utility": utility,
                "exposure": exposure,
                "utility_constraint_satisfied": utility >= float(utility_threshold),
            }
            repair_trace = self._failure_aware_trace_details(policy)
            if repair_trace:
                trace_item["failure_aware_repair"] = repair_trace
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

            ordered_action_values = tuple(
                action_orders[self._unit_id(unit)] for unit in units
            )
            for next_state_tuple, index, old_action, new_action in self._generate_neighbors(
                state,
                ordered_action_values,
            ):
                if next_state_tuple in visited or next_state_tuple in prepared:
                    continue
                if (
                    self.max_generated_states is not None
                    and len(prepared) >= self.max_generated_states
                ):
                    break
                next_policy, _ = prepare_state(next_state_tuple)
                priority = float(next_policy.exposure.total_exposure)
                state_origins[next_state_tuple] = {
                    "parent_state": self._state_map(units, state),
                    "parent_exposure": exposure,
                    "changed_unit_id": self._unit_id(units[index]),
                    "old_action": old_action,
                    "new_action": new_action,
                    "transition_type": self._transition_type(old_action, new_action),
                    "expanded_from_repair_success": bool(repair_trace.get("repair_success", False)),
                }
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
        search_prepared_count = len(prepared)
        utility_diagnostics_before_anchor = self._utility_diagnostics(utility_estimator)
        anchor_metadata: dict[str, Any] = {}
        if self.evaluate_all_retain_anchor:
            all_retain_state = tuple("retain" for _ in units)
            anchor_was_prepared = all_retain_state in prepared
            anchor_was_utility_cached = all_retain_state in utility_cache
            anchor_metadata = {
                "evaluate_all_retain_anchor": True,
                "all_retain_anchor_status": "pending",
                "utility_threshold": float(utility_threshold),
                "all_retain_anchor_cache_hit": anchor_was_utility_cached,
            }
            try:
                all_retain_policy, all_retain_observation = prepare_state(all_retain_state)
                all_retain_utility_estimate = evaluate_utility(
                    all_retain_state,
                    all_retain_policy,
                    all_retain_observation,
                )
                all_retain_exposure = float(all_retain_policy.exposure.total_exposure)
                all_retain_utility = float(all_retain_utility_estimate.utility)
                feasible_under_all_retain = all_retain_utility >= float(utility_threshold)
                anchor_metadata.update(
                    {
                        "all_retain_anchor_status": "ok",
                        "all_retain_exposure": all_retain_exposure,
                        "all_retain_utility": all_retain_utility,
                        "all_retain_utility_passed": feasible_under_all_retain,
                        "constraint_feasible_under_all_retain": feasible_under_all_retain,
                        "utility_feasibility": (
                            "feasible_under_all_retain"
                            if feasible_under_all_retain
                            else "infeasible_under_all_retain"
                        ),
                        "all_retain_anchor_exposure_cache_hit": anchor_was_prepared,
                    }
                )
            except Exception as exc:
                anchor_metadata.update(
                    {
                        "all_retain_anchor_status": "error",
                        "constraint_feasible_under_all_retain": None,
                        "utility_feasibility": "unknown_anchor_error",
                        "all_retain_anchor_error": f"{type(exc).__name__}: {exc}",
                        "all_retain_anchor_exposure_cache_hit": anchor_was_prepared,
                    }
                )
            utility_diagnostics_after_anchor = self._utility_diagnostics(utility_estimator)
            search_api_calls = self._counter_delta(
                utility_diagnostics_start.get("cloud_calls"),
                utility_diagnostics_before_anchor.get("cloud_calls"),
            )
            anchor_api_calls = self._counter_delta(
                utility_diagnostics_before_anchor.get("cloud_calls"),
                utility_diagnostics_after_anchor.get("cloud_calls"),
            )
            total_api_calls = self._counter_delta(
                utility_diagnostics_start.get("cloud_calls"),
                utility_diagnostics_after_anchor.get("cloud_calls"),
            )
            estimator_cache_hits = self._counter_delta(
                utility_diagnostics_before_anchor.get("cache_hits"),
                utility_diagnostics_after_anchor.get("cache_hits"),
            )
            response_cache_hits = self._counter_delta(
                utility_diagnostics_before_anchor.get("response_cache_hits"),
                utility_diagnostics_after_anchor.get("response_cache_hits"),
            )
            anchor_metadata.update(
                {
                    "search_api_calls": search_api_calls,
                    "anchor_api_calls": anchor_api_calls,
                    "total_api_calls": total_api_calls,
                    "all_retain_anchor_api_called": bool(anchor_api_calls),
                    "all_retain_anchor_cache_hit": bool(
                        anchor_was_utility_cached
                        or estimator_cache_hits
                        or response_cache_hits
                    ),
                    "search_utility_evaluations": len(evaluations),
                    "anchor_utility_evaluations": int(not anchor_was_utility_cached),
                    "anchor_exposure_evaluations": int(not anchor_was_prepared),
                }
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
                "max_generated_states": self.max_generated_states,
                "candidate_top_k": self.candidate_top_k,
                "fast_tie_candidate_count": len(candidate_snapshots),
                "fast_tie_candidates": candidate_snapshots,
                "candidate_rank_semantics": {
                    "fast_tie_rank": "ascending_fast_tie_total_exposure_then_descending_utility",
                    "feasible_discovery_rank": "priority_queue_feasible_state_discovery_order",
                },
                "evaluations": len(evaluations),
                "exposure_evaluations": search_prepared_count,
                "visited_states": len(visited),
                "generated_states": search_prepared_count,
                "queue_priority": "actual_exposure_estimator",
                "neighbor_mode": self.neighbor_mode,
                "action_expansion_order": list(ACTION_EXPANSION_ORDER),
                "action_expansion_orders": {
                    unit_id: list(order) for unit_id, order in action_orders.items()
                },
                "assumes_monotonic_exposure": False,
                "optimality_guarantee": False,
                "category_normalization_summary": summarize_category_normalization(units),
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
                "failure_aware_repair": self._failure_aware_diagnostics(utility_estimator),
                **anchor_metadata,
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
        action_orders = [self._action_expansion_order(unit) for unit in units]
        total_states = math.prod(len(order) for order in action_orders)
        complete = total_states <= max_states
        best_feasible: tuple[float, float, AllocationPolicy] | None = None
        best_any: tuple[float, float, AllocationPolicy] | None = None
        evaluated = 0
        for state in itertools.islice(itertools.product(*action_orders), max_states):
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
        return normalize_semantic_category(
            unit.get("semantic_category", unit.get("category", unit.get("label", "unknown"))),
            text=str(unit.get("raw_content", unit.get("text", "")) or ""),
        )

    def _action_expansion_order(self, unit: dict[str, Any]) -> tuple[str, ...]:
        metadata = unit.get("metadata") if isinstance(unit.get("metadata"), dict) else {}
        configured = metadata.get("action_expansion_order")
        if configured is None:
            # Backward-compatible configuration key. It defines candidate
            # expansion only and carries no monotonic exposure semantics.
            configured = metadata.get("action_ladder")
        if isinstance(configured, list) and configured:
            action_order = tuple(str(action).strip().lower() for action in configured)
        elif metadata.get("baseline_frozen"):
            action_order = ("retain",)
        else:
            action_order = ACTION_EXPANSION_ORDER
        invalid = set(action_order) - {action.value for action in InformationAction}
        if invalid:
            raise ValueError(f"Unsupported action expansion values: {sorted(invalid)}")
        if len(set(action_order)) != len(action_order):
            raise ValueError("Action expansion order cannot contain duplicates")
        return action_order

    def _action_ladder(self, unit: dict[str, Any]) -> tuple[str, ...]:
        """Deprecated compatibility wrapper for the old internal method name."""

        return self._action_expansion_order(unit)

    def _initial_action(self, unit: dict[str, Any], action_order: tuple[str, ...]) -> str:
        metadata = unit.get("metadata") if isinstance(unit.get("metadata"), dict) else {}
        if metadata.get("baseline_entity") and "obfuscate" in action_order:
            return "obfuscate"
        category = self._category(unit)
        dependency = float(unit.get("task_dependency", unit.get("dependency", 0.0)) or 0.0)
        role = str(unit.get("role", "") or "")
        if category == "prompt_context":
            return action_order[-1]
        if category == "holding_slot" or role == "target_slot":
            return "retain" if "retain" in action_order else action_order[-1]
        if category == "task_goal" or role == "task_goal":
            if "abstract" in action_order:
                return "abstract"
            return action_order[-1]
        if dependency >= 0.70:
            if "abstract" in action_order:
                return "abstract"
            return action_order[-1]
        if dependency >= 0.35 and "obfuscate" in action_order:
            return "obfuscate"
        return action_order[0]

    def _generate_neighbors(
        self,
        state: tuple[str, ...],
        action_orders: tuple[tuple[str, ...], ...],
    ) -> list[tuple[tuple[str, ...], int, str, str]]:
        """Generate unique one-unit action changes for the configured mode."""

        neighbors: list[tuple[tuple[str, ...], int, str, str]] = []
        seen: set[tuple[str, ...]] = set()
        for index, action_order in enumerate(action_orders):
            current_action = state[index]
            if current_action not in action_order:
                raise ValueError(
                    f"Current action {current_action!r} is absent from its expansion order"
                )
            if self.neighbor_mode == "ordered_forward":
                current_index = action_order.index(current_action)
                candidate_actions = action_order[current_index + 1:current_index + 2]
            else:
                candidate_actions = tuple(
                    action for action in action_order if action != current_action
                )
            for candidate_action in candidate_actions:
                next_state = list(state)
                next_state[index] = candidate_action
                next_state_tuple = tuple(next_state)
                if next_state_tuple == state or next_state_tuple in seen:
                    continue
                seen.add(next_state_tuple)
                neighbors.append(
                    (next_state_tuple, index, current_action, candidate_action)
                )
        return neighbors

    @staticmethod
    def _transition_type(old_action: str, new_action: str) -> str:
        if old_action == new_action:
            return "same"
        if new_action == "retain":
            return "to_retain"
        if old_action == "retain":
            return "from_retain"
        if old_action == "local" and new_action in TRANSFORMED_ACTIONS:
            return "local_to_transformed"
        if old_action in TRANSFORMED_ACTIONS and new_action == "local":
            return "transformed_to_local"
        if old_action in TRANSFORMED_ACTIONS and new_action in TRANSFORMED_ACTIONS:
            return "between_transforms"
        return "unknown"

    @staticmethod
    def _utility_diagnostics(utility_estimator: Any) -> dict[str, Any]:
        diagnostics = getattr(utility_estimator, "diagnostics", None)
        if callable(diagnostics):
            try:
                value = diagnostics()
                if isinstance(value, dict):
                    return dict(value)
            except Exception:
                pass
        return {
            "cloud_calls": getattr(utility_estimator, "cloud_calls", None),
            "cache_hits": getattr(utility_estimator, "cache_hits", None),
        }

    @staticmethod
    def _failure_aware_trace_details(policy: AllocationPolicy) -> dict[str, Any]:
        """Expose repair decisions without copying cloud answers into traces."""
        details = policy.utility.details if policy.utility is not None else {}
        if not isinstance(details, dict) or "repair_success" not in details:
            return {}
        return {
            key: details.get(key)
            for key in (
                "baseline_utility",
                "baseline_utility_pass",
                "refiner_called",
                "refiner_skip_reason",
                "refiner_changed_answer",
                "repair_success",
                "redact_equivalent_rate",
                "redact_equivalent_count",
                "full_pii_denominator",
            )
        }

    @classmethod
    def _failure_aware_diagnostics(cls, utility_estimator: Any) -> dict[str, Any] | None:
        diagnostics = cls._utility_diagnostics(utility_estimator)
        if not diagnostics.get("failure_aware_repair"):
            return None
        return {
            key: diagnostics.get(key)
            for key in (
                "failure_aware_repair",
                "repair_utility_threshold",
                "phase2_refine_min_redact_rate",
                "max_phase2_refiner_calls_per_item",
                "failure_aware_refiner_calls",
                "failure_aware_repair_successes",
                "failure_aware_skipped_baseline_pass",
                "failure_aware_skipped_low_redact",
                "failure_aware_skipped_budget",
            )
        }

    @staticmethod
    def _counter_delta(before: Any, after: Any) -> int | None:
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            return max(0, int(after - before))
        return None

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
