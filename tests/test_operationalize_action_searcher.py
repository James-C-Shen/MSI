from __future__ import annotations

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.exposure_estimator import PlaceholderExposureEstimator
from te_msi.allocation.schemas import ExposureEstimate, UtilityEstimate
from te_msi.allocation.searcher import OperationalizePriorityQueueSearcher


class RetainRequiredUtility:
    def estimate(self, cloud_observation, policy) -> UtilityEstimate:
        del cloud_observation
        retained = any(
            unit.action == InformationAction.RETAIN
            and unit.metadata.get("source_unit", {}).get("metadata", {}).get("baseline_entity")
            for unit in policy.allocated_units
        )
        return UtilityEstimate(
            utility=1.0 if retained else 0.0,
            details={
                "requires_baseline_entity_retain": True,
                "estimator": "test_end_task_utility",
                "is_end_task_utility": True,
                "utility_evidence_type": "official_end_task_metric",
            },
        )


class StateExposureEstimator:
    """Give the I2-relaxed state lower measured exposure than I1-relaxed."""

    def estimate(self, cloud_observation, policy) -> ExposureEstimate:
        del cloud_observation
        actions = {unit.unit_id: unit.action.value for unit in policy.allocated_units}
        if actions == {"I1": "abstract", "I2": "obfuscate"}:
            exposure = 0.8
        elif actions == {"I1": "obfuscate", "I2": "abstract"}:
            exposure = 0.2
        else:
            exposure = 0.1
        return ExposureEstimate(total_exposure=exposure, details={"actions": actions})


class AnyAbstractUtility:
    def estimate(self, cloud_observation, policy) -> UtilityEstimate:
        del cloud_observation
        passed = any(unit.action == InformationAction.ABSTRACT for unit in policy.allocated_units)
        return UtilityEstimate(utility=1.0 if passed else 0.0, details={
            "estimator": "test_end_task_utility", "is_end_task_utility": True,
            "utility_evidence_type": "official_end_task_metric",
        })


class AbstractOrRetainUtility:
    def estimate(self, cloud_observation, policy) -> UtilityEstimate:
        del cloud_observation
        passed = any(
            unit.action in {InformationAction.ABSTRACT, InformationAction.RETAIN}
            for unit in policy.allocated_units
        )
        return UtilityEstimate(utility=1.0 if passed else 0.0, details={
            "estimator": "test_end_task_utility", "is_end_task_utility": True,
            "utility_evidence_type": "official_end_task_metric",
        })


class RepairedInitialStateUtility:
    def estimate(self, cloud_observation, policy) -> UtilityEstimate:
        del cloud_observation
        repaired = policy.allocated_units[0].action == InformationAction.OBFUSCATE
        return UtilityEstimate(
            utility=1.0 if repaired else 0.0,
            details={
                "baseline_utility": 0.0,
                "baseline_utility_pass": False,
                "refiner_called": repaired,
                "refiner_skip_reason": "called" if repaired else "below_redact_gate",
                "refiner_changed_answer": repaired,
                "repair_success": repaired,
                "redact_equivalent_rate": 1.0 if repaired else 0.0,
                "redact_equivalent_count": 1 if repaired else 0,
                "full_pii_denominator": 1,
            },
        )


class RepairedInitialStateUtility:
    """Model a state whose cloud failure is repaired by the local refiner."""

    def estimate(self, cloud_observation, policy) -> UtilityEstimate:
        del cloud_observation
        repaired = policy.allocated_units[0].action == InformationAction.OBFUSCATE
        return UtilityEstimate(
            utility=1.0 if repaired else 0.0,
            details={
                "baseline_utility": 0.0,
                "baseline_utility_pass": False,
                "refiner_called": repaired,
                "refiner_skip_reason": "called" if repaired else "below_redact_gate",
                "refiner_changed_answer": repaired,
                "repair_success": repaired,
                "redact_equivalent_rate": 1.0 if repaired else 0.0,
                "redact_equivalent_count": 1 if repaired else 0,
                "full_pii_denominator": 1,
            },
        )


class LaterFeasibleStateHasLowerExposure:
    def estimate(self, cloud_observation, policy) -> ExposureEstimate:
        del cloud_observation
        action = policy.allocated_units[0].action
        exposure = 0.8 if action == InformationAction.ABSTRACT else 0.2
        return ExposureEstimate(total_exposure=exposure, details={})


class AnchorUtility:
    def __init__(self, retain_utility: float, *, fail_on_retain: bool = False) -> None:
        self.retain_utility = retain_utility
        self.fail_on_retain = fail_on_retain
        self.calls = 0
        self.cloud_calls = 0
        self.calls_by_state: dict[tuple[str, ...], int] = {}

    def estimate(self, cloud_observation, policy) -> UtilityEstimate:
        del cloud_observation
        self.calls += 1
        self.cloud_calls += 1
        state = tuple(unit.action.value for unit in policy.allocated_units)
        self.calls_by_state[state] = self.calls_by_state.get(state, 0) + 1
        if self.fail_on_retain and all(action == "retain" for action in state):
            raise RuntimeError("simulated anchor failure")
        if all(action == "retain" for action in state):
            utility = self.retain_utility
        elif any(action == "abstract" for action in state):
            utility = 0.85
        else:
            utility = 0.0
        return UtilityEstimate(utility=utility, details={
            "estimator": "test_end_task_utility", "is_end_task_utility": True,
            "utility_evidence_type": "official_end_task_metric",
        })

    def diagnostics(self) -> dict[str, int]:
        return {"cloud_calls": self.cloud_calls, "cache_hits": 0}


def test_operationalize_search_relaxes_redact_to_abstract_to_retain() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    units = [
        {
            "id": "I1",
            "raw_content": "Alice",
            "semantic_category": "person_name",
            "privacy_risk": 0.95,
            "task_dependency": 0.05,
            "metadata": {
                "baseline_entity": True,
                "baseline_abstract": "an individual",
                "baseline_redact": "[PERSON1]",
            },
        },
        {
            "id": "I2",
            "raw_content": " needs help.",
            "semantic_category": "prompt_context",
            "privacy_risk": 0.0,
            "task_dependency": 1.0,
            "metadata": {"baseline_entity": False},
        },
    ]
    candidates = ActionCandidateGenerator().generate(units, task)
    policy = OperationalizePriorityQueueSearcher(max_evaluations=8).search(
        task=task,
        units=units,
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=RetainRequiredUtility(),
        utility_threshold=0.8,
    )

    allocated = {unit.unit_id: unit for unit in policy.allocated_units}
    assert allocated["I1"].action == InformationAction.RETAIN
    assert policy.utility is not None and policy.utility.utility == 1.0
    assert policy.metadata["search_algorithm"] == "operationalize_priority_queue_v1"
    assert policy.metadata["evaluations"] == 3
    assert [item["state"]["I1"] for item in policy.metadata["search_trace"]] == [
        "obfuscate", "abstract", "retain"
    ]


def test_operationalize_search_respects_evaluation_limit() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    unit = {
        "id": "I1",
        "raw_content": "Alice",
        "semantic_category": "person_name",
        "privacy_risk": 0.95,
        "task_dependency": 0.05,
        "metadata": {"baseline_entity": True},
    }
    candidates = ActionCandidateGenerator().generate([unit], task)
    policy = OperationalizePriorityQueueSearcher(max_evaluations=1).search(
        task=task,
        units=[unit],
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=RetainRequiredUtility(),
        utility_threshold=0.8,
    )
    assert policy.metadata["evaluations"] == 1
    assert policy.metadata["visited_states"] == 1


def test_high_dependency_non_context_starts_from_abstract() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    unit = {
        "id": "I1",
        "raw_content": "a travel location",
        "semantic_category": "location",
        "privacy_risk": 0.75,
        "task_dependency": 0.70,
        "metadata": {"baseline_entity": False},
    }
    candidates = ActionCandidateGenerator().generate([unit], task)
    policy = OperationalizePriorityQueueSearcher(max_evaluations=1).search(
        task=task,
        units=[unit],
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=AnyAbstractUtility(),
        utility_threshold=0.8,
    )
    assert policy.metadata["initial_action_map"] == {"I1": "abstract"}
    assert policy.metadata["final_action_map"] == {"I1": "abstract"}


def test_local_first_initial_strategy_overrides_heuristic_seed() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    units = [
        {
            "id": "I1",
            "raw_content": "Alice",
            "semantic_category": "person_name",
            "privacy_risk": 0.95,
            "task_dependency": 0.05,
            "metadata": {"baseline_entity": True},
        },
        {
            "id": "I2",
            "raw_content": "a travel location",
            "semantic_category": "location",
            "privacy_risk": 0.75,
            "task_dependency": 0.70,
            "metadata": {"baseline_entity": False},
        },
    ]
    candidates = ActionCandidateGenerator().generate(units, task)
    policy = OperationalizePriorityQueueSearcher(
        max_evaluations=1,
        initial_action_strategy="local_first",
    ).search(
        task=task,
        units=units,
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=RetainRequiredUtility(),
        utility_threshold=0.8,
    )

    assert policy.metadata["initial_action_strategy"] == "local_first"
    assert policy.metadata["initial_action_map"] == {"I1": "local", "I2": "local"}


def test_exhaustive_best_reports_complete_small_space() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    unit = {
        "id": "I1",
        "raw_content": "Alice",
        "semantic_category": "person_name",
        "privacy_risk": 0.95,
        "task_dependency": 0.05,
        "metadata": {"baseline_entity": True},
    }
    candidates = ActionCandidateGenerator().generate([unit], task)
    result = OperationalizePriorityQueueSearcher(max_evaluations=2).exhaustive_best(
        task=task,
        units=[unit],
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=AnyAbstractUtility(),
        utility_threshold=0.8,
        max_states=4,
    )
    assert result["complete"] is True
    assert result["total_states"] == 4
    assert result["feasible"] is True


def test_operationalize_search_queue_uses_measured_exposure() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    units = [
        {
            "id": unit_id,
            "raw_content": name,
            "semantic_category": "person_name",
            "privacy_risk": 0.9,
            "task_dependency": 0.1,
            "metadata": {"baseline_entity": True},
        }
        for unit_id, name in (("I1", "Alice"), ("I2", "Bob"))
    ]
    candidates = ActionCandidateGenerator().generate(units, task)
    policy = OperationalizePriorityQueueSearcher(max_evaluations=3).search(
        task=task,
        units=units,
        candidates=candidates,
        exposure_estimator=StateExposureEstimator(),
        utility_estimator=AnyAbstractUtility(),
        utility_threshold=0.8,
    )

    assert policy.metadata["queue_priority"] == "actual_exposure_estimator"
    assert policy.metadata["evaluations"] == 2
    assert policy.metadata["final_action_map"] == {"I1": "obfuscate", "I2": "abstract"}
    assert policy.metadata["search_trace"][1]["exposure"] == 0.2


def test_operationalize_search_zero_limit_means_unlimited() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    unit = {
        "id": "I1",
        "raw_content": "Alice",
        "semantic_category": "person_name",
        "privacy_risk": 0.95,
        "task_dependency": 0.05,
        "metadata": {"baseline_entity": True},
    }
    candidates = ActionCandidateGenerator().generate([unit], task)
    policy = OperationalizePriorityQueueSearcher(max_evaluations=None).search(
        task=task,
        units=[unit],
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=RetainRequiredUtility(),
        utility_threshold=0.8,
    )
    assert policy.metadata["evaluations"] == 3
    assert policy.metadata["max_evaluations"] is None


def test_operationalize_search_reports_state_progress() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    unit = {
        "id": "I1",
        "raw_content": "Alice",
        "semantic_category": "person_name",
        "privacy_risk": 0.95,
        "task_dependency": 0.05,
        "metadata": {"baseline_entity": True},
    }
    candidates = ActionCandidateGenerator().generate([unit], task)
    states: list[dict[str, object]] = []
    OperationalizePriorityQueueSearcher(max_evaluations=2).search(
        task=task,
        units=[unit],
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=RetainRequiredUtility(),
        utility_threshold=0.8,
        progress_callback=states.append,
    )

    assert [item["evaluations"] for item in states] == [1, 2]


def test_operationalize_search_retains_multiple_fast_tie_candidates() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    unit = {
        "id": "I1",
        "raw_content": "Alice",
        "semantic_category": "person_name",
        "privacy_risk": 0.95,
        "task_dependency": 0.05,
        "metadata": {"baseline_entity": True},
    }
    candidates = ActionCandidateGenerator().generate([unit], task)
    policy = OperationalizePriorityQueueSearcher(
        max_evaluations=None,
        candidate_top_k=2,
    ).search(
        task=task,
        units=[unit],
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=AbstractOrRetainUtility(),
        utility_threshold=0.8,
    )

    assert policy.metadata["candidate_top_k"] == 2
    assert policy.metadata["fast_tie_candidate_count"] == 2
    assert [candidate["state"]["I1"] for candidate in policy.metadata["fast_tie_candidates"]] == [
        "abstract",
        "retain",
    ]


def test_repaired_state_expands_search_successors() -> None:
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    unit = {
        "id": "I1",
        "raw_content": "Alice",
        "semantic_category": "person_name",
        "privacy_risk": 0.95,
        "task_dependency": 0.05,
        "metadata": {"baseline_entity": True},
    }
    candidates = ActionCandidateGenerator().generate([unit], task)
    policy = OperationalizePriorityQueueSearcher(
        max_evaluations=2,
        candidate_top_k=2,
    ).search(
        task=task,
        units=[unit],
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=RepairedInitialStateUtility(),
        utility_threshold=0.8,
    )

    trace = policy.metadata["search_trace"]
    assert trace[0]["failure_aware_repair"]["repair_success"] is True
    assert trace[1]["expanded_from_repair_success"] is True


def _anchor_search(utility, *, enabled: bool, candidate_top_k: int = 1):
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    unit = {
        "id": "I1",
        "raw_content": "Alice",
        "semantic_category": "person_name",
        "privacy_risk": 0.95,
        "task_dependency": 0.05,
        "metadata": {"baseline_entity": True},
    }
    candidates = ActionCandidateGenerator().generate([unit], task)
    return OperationalizePriorityQueueSearcher(
        max_evaluations=None,
        candidate_top_k=candidate_top_k,
        evaluate_all_retain_anchor=enabled,
    ).search(
        task=task,
        units=[unit],
        candidates=candidates,
        exposure_estimator=PlaceholderExposureEstimator(),
        utility_estimator=utility,
        utility_threshold=0.8,
    )


def test_all_retain_anchor_reports_feasible_without_replacing_search_result() -> None:
    utility = AnchorUtility(0.9)
    policy = _anchor_search(utility, enabled=True)

    assert policy.metadata["constraint_feasible_under_all_retain"] is True
    assert policy.metadata["all_retain_utility"] == 0.9
    assert policy.metadata["utility_feasibility"] == "feasible_under_all_retain"
    assert policy.metadata["final_action_map"] == {"I1": "abstract"}
    assert policy.metadata["anchor_utility_evaluations"] == 1
    assert policy.metadata["search_api_calls"] == 2
    assert policy.metadata["anchor_api_calls"] == 1
    assert policy.metadata["total_api_calls"] == 3
    assert policy.metadata["all_retain_anchor_api_called"] is True


def test_all_retain_anchor_distinguishes_infeasible_from_search_failure() -> None:
    utility = AnchorUtility(0.7)
    policy = _anchor_search(utility, enabled=True)

    assert policy.metadata["constraint_feasible_under_all_retain"] is False
    assert policy.metadata["utility_feasibility"] == "infeasible_under_all_retain"
    assert policy.metadata["all_retain_anchor_status"] == "ok"


def test_disabled_anchor_preserves_call_count_and_omits_anchor_metadata() -> None:
    utility = AnchorUtility(0.9)
    policy = _anchor_search(utility, enabled=False)

    assert utility.calls == policy.metadata["evaluations"]
    assert "evaluate_all_retain_anchor" not in policy.metadata
    assert "constraint_feasible_under_all_retain" not in policy.metadata


def test_anchor_reuses_utility_cache_when_all_retain_was_searched() -> None:
    utility = AnchorUtility(0.9)
    policy = _anchor_search(utility, enabled=True, candidate_top_k=2)

    assert utility.calls_by_state[("retain",)] == 1
    assert policy.metadata["all_retain_anchor_cache_hit"] is True
    assert policy.metadata["anchor_utility_evaluations"] == 0
    assert policy.metadata["anchor_api_calls"] == 0
    assert policy.metadata["all_retain_anchor_api_called"] is False


def test_anchor_error_is_not_reported_as_infeasible() -> None:
    utility = AnchorUtility(0.9, fail_on_retain=True)
    policy = _anchor_search(utility, enabled=True)

    assert policy.metadata["all_retain_anchor_status"] == "error"
    assert policy.metadata["constraint_feasible_under_all_retain"] is None
    assert policy.metadata["utility_feasibility"] == "unknown_anchor_error"
    assert policy.metadata["final_action_map"] == {"I1": "abstract"}
