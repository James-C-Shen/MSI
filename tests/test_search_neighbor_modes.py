from __future__ import annotations

from typing import Callable

from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.schemas import ExposureEstimate, UtilityEstimate
from te_msi.allocation.searcher import (
    ACTION_EXPANSION_ORDER,
    ACTION_LADDER,
    OperationalizePriorityQueueSearcher,
)


class CountingExposureEstimator:
    def __init__(self, score: Callable[[dict[str, str]], float] | None = None) -> None:
        self.calls = 0
        self.score = score or (lambda actions: sum(ACTION_EXPANSION_ORDER.index(value) for value in actions.values()) / 10.0)

    def estimate(self, cloud_observation, policy) -> ExposureEstimate:
        del cloud_observation
        self.calls += 1
        actions = {unit.unit_id: unit.action.value for unit in policy.allocated_units}
        return ExposureEstimate(total_exposure=self.score(actions), details={"actions": actions})


class CountingUtilityEstimator:
    def __init__(self, score: Callable[[dict[str, str]], float] | None = None) -> None:
        self.calls = 0
        self.score = score or (lambda actions: 0.0)

    def estimate(self, cloud_observation, policy) -> UtilityEstimate:
        del cloud_observation
        self.calls += 1
        actions = {unit.unit_id: unit.action.value for unit in policy.allocated_units}
        return UtilityEstimate(utility=self.score(actions), details={"actions": actions})


def _units(count: int = 2) -> list[dict[str, object]]:
    return [
        {
            "id": f"I{index}",
            "raw_content": name,
            "semantic_category": "person_name",
            "privacy_risk": 0.9,
            "task_dependency": 0.1,
            "metadata": {"baseline_entity": True},
        }
        for index, name in enumerate(("Alice", "Bob", "Carol")[:count], 1)
    ]


def _search(
    searcher: OperationalizePriorityQueueSearcher,
    units: list[dict[str, object]],
    exposure_estimator: CountingExposureEstimator,
    utility_estimator: CountingUtilityEstimator,
):
    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    candidates = ActionCandidateGenerator().generate(units, task)
    return searcher.search(
        task=task,
        units=units,
        candidates=candidates,
        exposure_estimator=exposure_estimator,
        utility_estimator=utility_estimator,
        utility_threshold=0.8,
    )


def test_action_ladder_alias_preserves_import_compatibility() -> None:
    assert ACTION_LADDER is ACTION_EXPANSION_ORDER


def test_ordered_forward_is_default_and_only_generates_next_actions() -> None:
    searcher = OperationalizePriorityQueueSearcher()
    action_orders = (ACTION_EXPANSION_ORDER, ACTION_EXPANSION_ORDER)

    neighbors = searcher._generate_neighbors(
        ("obfuscate", "abstract"),
        action_orders,
    )

    assert searcher.neighbor_mode == "ordered_forward"
    assert [neighbor[0] for neighbor in neighbors] == [
        ("abstract", "abstract"),
        ("obfuscate", "retain"),
    ]


def test_all_actions_generates_six_unique_single_unit_neighbors() -> None:
    searcher = OperationalizePriorityQueueSearcher(neighbor_mode="all_actions")
    state = ("obfuscate", "abstract")

    neighbors = searcher._generate_neighbors(
        state,
        (ACTION_EXPANSION_ORDER, ACTION_EXPANSION_ORDER),
    )
    neighbor_states = [neighbor[0] for neighbor in neighbors]

    assert len(neighbor_states) == len(set(neighbor_states)) == 6
    assert set(neighbor_states) == {
        ("local", "abstract"),
        ("abstract", "abstract"),
        ("retain", "abstract"),
        ("obfuscate", "local"),
        ("obfuscate", "obfuscate"),
        ("obfuscate", "retain"),
    }
    assert all(
        sum(left != right for left, right in zip(state, neighbor)) == 1
        for neighbor in neighbor_states
    )


def test_all_actions_visited_and_prepared_caches_evaluate_each_state_once() -> None:
    units = _units(2)
    exposure = CountingExposureEstimator()
    utility = CountingUtilityEstimator()

    policy = _search(
        OperationalizePriorityQueueSearcher(
            max_evaluations=None,
            neighbor_mode="all_actions",
        ),
        units,
        exposure,
        utility,
    )

    assert policy.metadata["neighbor_mode"] == "all_actions"
    assert policy.metadata["action_expansion_order"] == list(ACTION_EXPANSION_ORDER)
    assert policy.metadata["assumes_monotonic_exposure"] is False
    assert policy.metadata["generated_states"] == 16
    assert policy.metadata["visited_states"] == 16
    assert exposure.calls == 16
    assert utility.calls == 16


def test_all_actions_priority_queue_uses_actual_non_monotonic_exposure() -> None:
    units = _units(2)

    def exposure_score(actions: dict[str, str]) -> float:
        if actions == {"I1": "obfuscate", "I2": "abstract"}:
            return 0.20
        if actions == {"I1": "abstract", "I2": "obfuscate"}:
            return 0.50
        if "retain" in actions.values():
            return 1.00
        if "local" in actions.values():
            return 0.70
        return 0.40

    def utility_score(actions: dict[str, str]) -> float:
        return 1.0 if actions == {"I1": "obfuscate", "I2": "abstract"} else 0.0

    policy = _search(
        OperationalizePriorityQueueSearcher(
            max_evaluations=8,
            neighbor_mode="all_actions",
        ),
        units,
        CountingExposureEstimator(exposure_score),
        CountingUtilityEstimator(utility_score),
    )

    assert policy.metadata["final_action_map"] == {
        "I1": "obfuscate",
        "I2": "abstract",
    }
    assert [item["exposure"] for item in policy.metadata["search_trace"]] == [0.40, 0.20]
    transition = policy.metadata["search_trace"][1]
    assert transition["changed_unit_id"] == "I2"
    assert transition["old_action"] == "obfuscate"
    assert transition["new_action"] == "abstract"
    assert transition["transition_type"] == "between_transforms"


def test_all_actions_first_feasible_matches_exhaustive_oracle_in_small_space() -> None:
    units = _units(1)
    exposure_values = {
        "local": 0.10,
        "obfuscate": 0.50,
        "abstract": 0.25,
        "retain": 1.00,
    }

    def exposure_score(actions: dict[str, str]) -> float:
        return exposure_values[actions["I1"]]

    def utility_score(actions: dict[str, str]) -> float:
        return 1.0 if actions["I1"] in {"abstract", "retain"} else 0.0

    task = {"task_type": "open_ended_chat", "instruction": "answer"}
    candidates = ActionCandidateGenerator().generate(units, task)
    searcher = OperationalizePriorityQueueSearcher(
        max_evaluations=None,
        neighbor_mode="all_actions",
    )
    policy = searcher.search(
        task=task,
        units=units,
        candidates=candidates,
        exposure_estimator=CountingExposureEstimator(exposure_score),
        utility_estimator=CountingUtilityEstimator(utility_score),
        utility_threshold=0.8,
    )
    exhaustive = searcher.exhaustive_best(
        task=task,
        units=units,
        candidates=candidates,
        exposure_estimator=CountingExposureEstimator(exposure_score),
        utility_estimator=CountingUtilityEstimator(utility_score),
        utility_threshold=0.8,
        max_states=4,
    )

    assert exhaustive["complete"] is True
    assert policy.exposure is not None
    assert policy.exposure.total_exposure == exhaustive["optimal_exposure"] == 0.25


def test_max_generated_states_is_a_hard_preparation_limit() -> None:
    units = _units(2)
    exposure = CountingExposureEstimator()
    utility = CountingUtilityEstimator()

    policy = _search(
        OperationalizePriorityQueueSearcher(
            max_evaluations=None,
            neighbor_mode="all_actions",
            max_generated_states=5,
        ),
        units,
        exposure,
        utility,
    )

    assert policy.metadata["generated_states"] == 5
    assert exposure.calls == 5


def test_beam_search_reports_width_and_finds_feasible_state() -> None:
    units = _units(2)

    def utility_score(actions: dict[str, str]) -> float:
        return 1.0 if "abstract" in actions.values() else 0.0

    policy = _search(
        OperationalizePriorityQueueSearcher(
            max_evaluations=None,
            search_strategy="beam",
            beam_width=4,
        ),
        units,
        CountingExposureEstimator(),
        CountingUtilityEstimator(utility_score),
    )

    assert policy.metadata["search_algorithm"] == "operationalize_beam_v1"
    assert policy.metadata["search_strategy"] == "beam"
    assert policy.metadata["beam_width"] == 4
    assert policy.metadata["beam_fallback"] is False
    assert policy.metadata["utility_constraint_satisfied"] is True


def test_beam_search_falls_back_to_priority_queue_when_beam_misses_state() -> None:
    units = _units(2)

    def exposure_score(actions: dict[str, str]) -> float:
        if actions == {"I1": "abstract", "I2": "obfuscate"}:
            return 0.10
        if actions == {"I1": "obfuscate", "I2": "abstract"}:
            return 0.20
        return 0.30

    def utility_score(actions: dict[str, str]) -> float:
        return 1.0 if actions == {"I1": "obfuscate", "I2": "abstract"} else 0.0

    policy = _search(
        OperationalizePriorityQueueSearcher(
            max_evaluations=None,
            search_strategy="beam",
            beam_width=1,
        ),
        units,
        CountingExposureEstimator(exposure_score),
        CountingUtilityEstimator(utility_score),
    )

    assert policy.metadata["beam_fallback"] is True
    assert policy.metadata["beam_width"] == 1
    assert policy.metadata["final_action_map"] == {
        "I1": "obfuscate",
        "I2": "abstract",
    }
    assert policy.utility is not None and policy.utility.utility == 1.0
