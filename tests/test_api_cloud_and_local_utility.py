from __future__ import annotations

import json
from types import SimpleNamespace

from te_msi.allocation.schemas import AllocatedInformationUnit, AllocationPolicy, CloudObservation, ExposureEstimate
from te_msi.allocation.actions import InformationAction
from te_msi.baseline.operationalize_search import CloudSearchUtilityEstimator
from te_msi.pipeline.model_client import OpenAIChatModelClient, cloud_thinking_extra_body
from te_msi.pipeline.request_builder import CloudRequestBuilder


class FakeCompletions:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Option B"))])


class FlakyCompletions(FakeCompletions):
    def __init__(self) -> None:
        super().__init__()
        self.remaining_failures = 1

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.remaining_failures:
            self.remaining_failures -= 1
            raise TimeoutError("temporary timeout")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Option B"))])


class FakeOpenAI:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions())


class FakeLocalClient:
    def __init__(self) -> None:
        self.generate_count = 0

    def generate(self, prompt: str) -> str:
        del prompt
        self.generate_count += 1
        return "Option B"


def _policy() -> AllocationPolicy:
    return AllocationPolicy(
        name="test",
        allocated_units=[
            AllocatedInformationUnit(
                unit_id="I1",
                raw_content="Alice",
                semantic_category="person_name",
                privacy_risk=0.9,
                task_dependency=0.1,
                action=InformationAction.OBFUSCATE,
                transformed_content="[PERSON1]",
                visible_to_cloud=True,
                span=[0, 5],
                metadata={"source_unit": {"id": "I1", "raw_content": "Alice"}},
            )
        ],
        exposure=ExposureEstimate(0.1, {
            "minimal_cloud_request": "transformed",
            "request_emission_consistency": {"valid": True},
        }),
    )


def _observation(policy: AllocationPolicy) -> CloudObservation:
    artifact = CloudRequestBuilder().build(
        task={"task_type": "legal_holding_selection"},
        allocated_units=policy.allocated_units,
    )
    policy.exposure.details.update({
        "minimal_cloud_request": artifact.request_text,
        "request_emission_consistency": artifact.validation.to_dict(),
    })
    return CloudObservation.from_request_artifact(
        task={"task_type": "legal_holding_selection"},
        artifact=artifact,
        allocated_units=policy.allocated_units,
    )


def _test_observation(policy: AllocationPolicy) -> CloudObservation:
    request = str(policy.exposure.details["minimal_cloud_request"])
    return CloudObservation(
        task={},
        request_text=request,
        request_hash=f"test-{request}",
        request_mode="test",
        visible_information_units=(),
        emission_manifest=(),
        metadata={},
    )


def _policy_with_action(action: InformationAction, request: str) -> AllocationPolicy:
    policy = _policy()
    policy.allocated_units[0].action = action
    policy.exposure = ExposureEstimate(0.1, {
        "minimal_cloud_request": request,
        "request_emission_consistency": {"valid": True},
    })
    return policy


def test_openai_cloud_client_uses_requested_model() -> None:
    client = FakeOpenAI()
    model = OpenAIChatModelClient(api_key="test", model="gpt-4.1-nano", client=client)
    assert model.generate("hello") == "Option B"
    request = client.chat.completions.calls[0]
    assert request["model"] == "gpt-4.1-nano"
    assert request["max_tokens"] == 128


def test_cloud_thinking_extension_is_forwarded_and_part_of_request_configuration() -> None:
    client = FakeOpenAI()
    model = OpenAIChatModelClient(
        api_key="test",
        model="deepseek-v4-pro",
        client=client,
        extra_body=cloud_thinking_extra_body("disabled"),
    )
    assert model.generate("hello") == "Option B"
    request = client.chat.completions.calls[0]
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}


def test_cloud_thinking_extension_validates_mode() -> None:
    assert cloud_thinking_extra_body("auto") is None
    assert cloud_thinking_extra_body("enabled") == {"thinking": {"type": "enabled"}}
    try:
        cloud_thinking_extra_body("invalid")
    except ValueError as exc:
        assert "thinking mode" in str(exc)
    else:
        raise AssertionError("Invalid thinking mode must fail")


def test_openai_cloud_client_reuses_response_cache(tmp_path) -> None:
    from te_msi.utility.cache import JSONLCache

    client = FakeOpenAI()
    model = OpenAIChatModelClient(
        api_key="test",
        model="gpt-4.1-nano",
        client=client,
        cache=JSONLCache(tmp_path / "cloud.jsonl"),
    )
    assert model.generate("same request") == "Option B"
    assert model.generate("same request") == "Option B"
    assert len(client.chat.completions.calls) == 1
    assert model.diagnostics()["cache"]["hits"] == 1


def test_openai_cloud_client_retries_transient_timeout() -> None:
    client = FakeOpenAI()
    client.chat.completions = FlakyCompletions()
    model = OpenAIChatModelClient(
        api_key="test",
        client=client,
        max_retries=1,
        retry_backoff_seconds=0,
    )
    assert model.generate("temporary failure") == "Option B"
    assert model.diagnostics()["api_calls"] == 2
    assert model.diagnostics()["retries"] == 1
    assert model.diagnostics()["failures"] == 0


def test_search_utility_scores_local_refined_response() -> None:
    row = {
        "dataset": "casehold",
        "prompt": "Choose an answer.",
        "task": {"task_type": "legal_holding_selection", "instruction": "choose"},
        "gold": {"options": ["Option A", "Option B"], "correct_choice": 1},
        "information_units": [{"id": "I1", "raw_content": "Alice", "span": [0, 5]}],
    }
    cloud = type("Cloud", (), {"generate": lambda self, request: "Option A"})()
    local = FakeLocalClient()
    estimator = CloudSearchUtilityEstimator(
        row,
        cloud,
        local_client=local,
        original_prompt=row["prompt"],
        task=row["task"],
        information_units=row["information_units"],
    )
    policy = _policy()
    observation = _observation(policy)
    result = estimator.estimate(observation, policy)
    assert result.utility == 1.0
    assert result.details["cloud_response"] == "Option A"
    assert result.details["final_response"] == "Option B"
    assert result.details["evaluation"]["predicted_choice_label"] == "B"
    assert local.generate_count == 1
    diagnostics = estimator.diagnostics()
    assert diagnostics["local_refine_calls"] == 1
    assert diagnostics["timing"]["local_refinement_seconds"] >= 0.0
    assert diagnostics["timing"]["utility_evaluation_seconds"] >= 0.0


def test_failure_aware_repair_enforces_gate_and_budget() -> None:
    row = {
        "dataset": "casehold",
        "prompt": "Choose an answer.",
        "task": {"task_type": "legal_holding_selection", "instruction": "choose"},
        "gold": {"options": ["Option A", "Option B"], "correct_choice": 1},
        "information_units": [{"id": "I1", "raw_content": "Alice", "span": [0, 5]}],
    }
    cloud = type("Cloud", (), {"generate": lambda self, request: "Option A"})()
    local = FakeLocalClient()
    estimator = CloudSearchUtilityEstimator(
        row,
        cloud,
        local_client=local,
        original_prompt=row["prompt"],
        task=row["task"],
        information_units=row["information_units"],
        failure_aware_repair=True,
        repair_utility_threshold=0.8,
        phase2_refine_min_redact_rate=0.7,
        max_phase2_refiner_calls_per_item=1,
    )

    repaired_policy = _policy()
    repaired = estimator.estimate(_test_observation(repaired_policy), repaired_policy)
    assert repaired.utility == 1.0
    assert repaired.details["baseline_utility"] == 0.0
    assert repaired.details["repair_success"] is True
    assert repaired.details["redact_equivalent_rate"] == 1.0

    budget_policy = _policy_with_action(InformationAction.LOCAL, "local request")
    budget_skipped = estimator.estimate(_test_observation(budget_policy), budget_policy)
    assert budget_skipped.details["refiner_skip_reason"] == "refiner_budget_exhausted"
    assert local.generate_count == 1

    low_gate = CloudSearchUtilityEstimator(
        row,
        cloud,
        local_client=FakeLocalClient(),
        failure_aware_repair=True,
        repair_utility_threshold=0.8,
        phase2_refine_min_redact_rate=0.7,
    )
    abstract_policy = _policy_with_action(InformationAction.ABSTRACT, "abstract request")
    low_gate = low_gate.estimate(_test_observation(abstract_policy), abstract_policy)
    assert low_gate.details["refiner_skip_reason"] == "below_redact_gate"


def test_search_utility_seeded_response_is_reported_as_response_cache_hit() -> None:
    row = {
        "dataset": "casehold",
        "prompt": "Choose an answer.",
        "task": {"task_type": "legal_holding_selection", "instruction": "choose"},
        "gold": {"options": ["Option A", "Option B"], "correct_choice": 1},
    }

    class FailingCloud:
        def generate(self, request: str) -> str:
            raise AssertionError(f"cloud must not be called: {request}")

    estimator = CloudSearchUtilityEstimator(row, FailingCloud())
    policy = _policy()
    estimator.seed_response(policy, "Option B", "seeded request")

    result = estimator.estimate(_observation(policy), policy)

    assert result.utility == 1.0
    assert estimator.diagnostics()["cloud_calls"] == 0
    assert estimator.diagnostics()["response_cache_hits"] == 1
