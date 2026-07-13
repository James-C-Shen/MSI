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
            details={"requires_baseline_entity_retain": True},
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
        return UtilityEstimate(utility=1.0 if passed else 0.0, details={})


class AbstractOrRetainUtility:
    def estimate(self, cloud_observation, policy) -> UtilityEstimate:
        del cloud_observation
        passed = any(
            unit.action in {InformationAction.ABSTRACT, InformationAction.RETAIN}
            for unit in policy.allocated_units
        )
        return UtilityEstimate(utility=1.0 if passed else 0.0, details={})


class LaterFeasibleStateHasLowerExposure:
    def estimate(self, cloud_observation, policy) -> ExposureEstimate:
        del cloud_observation
        action = policy.allocated_units[0].action
        exposure = 0.8 if action == InformationAction.ABSTRACT else 0.2
        return ExposureEstimate(total_exposure=exposure, details={})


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


def test_fast_tie_rank_is_exposure_order_not_discovery_order() -> None:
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
        exposure_estimator=LaterFeasibleStateHasLowerExposure(),
        utility_estimator=AbstractOrRetainUtility(),
        utility_threshold=0.8,
    )

    snapshots = policy.metadata["fast_tie_candidates"]
    assert [item["state"]["I1"] for item in snapshots] == ["retain", "abstract"]
    assert [item["fast_tie_rank"] for item in snapshots] == [1, 2]
    assert [item["feasible_discovery_rank"] for item in snapshots] == [2, 1]
    assert policy.metadata["candidate_rank_semantics"]["fast_tie_rank"].startswith("ascending_")
    assert policy.metadata["final_action_map"] == {"I1": "retain"}
