from __future__ import annotations

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.exposure_estimator import PlaceholderExposureEstimator
from te_msi.allocation.schemas import UtilityEstimate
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
