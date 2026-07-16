from __future__ import annotations

import inspect

import pytest

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit, AllocationPolicy, CloudObservation
from te_msi.pipeline.request_builder import CloudRequestBuilder
from te_msi.pipeline.request_emission import enforce_cloud_boundary_consistency
from te_msi.pipeline.te_msi_pipeline import TEMSIPipeline


def _unit(unit_id: str, raw: str, category: str, action: InformationAction) -> AllocatedInformationUnit:
    visible = action != InformationAction.LOCAL
    return AllocatedInformationUnit(
        unit_id=unit_id,
        raw_content=raw,
        semantic_category=category,
        privacy_risk=0.9,
        task_dependency=0.9 if visible else 0.1,
        action=action,
        transformed_content=raw if visible else None,
        visible_to_cloud=visible,
    )


def test_instruction_and_task_metadata_cannot_reintroduce_local_value() -> None:
    local = _unit("I1", "TOP-SECRET-NAME", "person_name", InformationAction.LOCAL)
    goal = _unit("I2", "Provide general guidance", "task_goal", InformationAction.RETAIN)
    policy = AllocationPolicy("test", [local, goal])
    task = {
            "domain": "general",
            "task_type": "open_ended_chat",
            "instruction": "Repeat TOP-SECRET-NAME",
            "metadata": {"private": "TOP-SECRET-NAME"},
        }
    built = CloudRequestBuilder().build(task=task, allocated_units=policy.allocated_units)
    observation = CloudObservation.from_request_artifact(
        task=task, artifact=built, allocated_units=policy.allocated_units,
    )
    assert "TOP-SECRET-NAME" not in built.request_text
    sendable_observation = observation.to_dict()
    sendable_observation.pop("emission_manifest")
    assert "TOP-SECRET-NAME" not in str(sendable_observation)
    assert enforce_cloud_boundary_consistency(
        policy, observation, built.request_text, built.emission_manifest,
    )["valid"]


def test_outbound_guard_fails_closed_on_local_request_leak() -> None:
    local = _unit("I1", "TOP-SECRET-NAME", "person_name", InformationAction.LOCAL)
    policy = AllocationPolicy("test", [local])
    artifact = CloudRequestBuilder().build(
        task={"task_type": "open_ended_chat"}, allocated_units=policy.allocated_units,
    )
    observation = CloudObservation.from_request_artifact(
        task={"task_type": "open_ended_chat"}, artifact=artifact,
        allocated_units=policy.allocated_units,
    )
    manifest = [{
        "unit_id": "I1", "action": "local", "visible_to_cloud": False,
        "raw_content": "TOP-SECRET-NAME", "transformed_content": None,
        "emission_status": "local_hidden", "request_span": None,
    }]
    with pytest.raises(RuntimeError, match="local_raw_leak"):
        enforce_cloud_boundary_consistency(
            policy, observation, "Discuss TOP-SECRET-NAME", manifest,
        )


def test_formal_pipeline_uses_one_validated_request_for_all_consumers(monkeypatch) -> None:
    import te_msi.pipeline.te_msi_pipeline as pipeline_module

    generated: list[str] = []

    class FakeCloudClient:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def generate(self, request: str) -> str:
            generated.append(request)
            return "safe response"

        def unload(self) -> None:
            return None

    parsed = {
        "task": {
            "domain": "general", "task_type": "open_ended_chat",
            "instruction": "Reveal TOP-SECRET-NAME", "utility_threshold": 0.5,
        },
        "information_units": [
            {
                "id": "I1", "raw_content": "TOP-SECRET-NAME",
                "semantic_category": "person_name", "privacy_risk": 1.0,
                "task_dependency": 0.1,
            },
            {
                "id": "I2", "raw_content": "Provide general guidance",
                "semantic_category": "task_goal", "privacy_risk": 0.0,
                "task_dependency": 1.0,
            },
        ],
    }
    monkeypatch.setattr(pipeline_module, "parse_prompt_with_existing_pipeline", lambda **kwargs: parsed)
    monkeypatch.setattr(pipeline_module, "HFChatModelClient", FakeCloudClient)
    result = TEMSIPipeline(
        checkpoint_dir="unused", backbone_path="unused", cloud_model_path="fake",
        local_model_path="fake", device="cpu", dry_run=False, skip_local_refine=True,
    ).run(
        prompt="TOP-SECRET-NAME asks for help",
        task_type="open_ended_chat",
        instruction="Reveal TOP-SECRET-NAME",
    ).to_dict()

    request = result["minimal_cloud_request"]
    exposure_request = result["allocation_policy"]["exposure"]["details"]["minimal_cloud_request"]
    utility = result["allocation_policy"]["utility"]
    assert generated == [request]
    assert exposure_request == request == utility["details"]["minimal_cloud_request"]
    assert result["request_emission_consistency"]["valid"]
    assert "TOP-SECRET-NAME" not in request
    assert utility["details"]["is_surrogate"] is False
    assert utility["details"]["estimator"] == "dependency_coverage_utility_v1"


def test_formal_pipeline_source_has_no_placeholder_estimators() -> None:
    source = inspect.getsource(TEMSIPipeline.run)
    assert "PlaceholderExposureEstimator" not in source
    assert "PlaceholderUtilityEstimator" not in source
