import pytest

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit, AllocationPolicy, CloudObservation
from te_msi.pipeline.action_comparison import build_source_reconstructed_cloud_request
from te_msi.pipeline.request_builder import CloudRequestBuilder, RequestMode
from te_msi.pipeline.request_emission import CloudRequestArtifact
from te_msi.pipeline.te_msi_pipeline import build_minimal_cloud_request


def retained():
    return AllocatedInformationUnit(
        "I1", "fever", "symptom", 0.5, 0.5,
        InformationAction.RETAIN, None, True, span=[0, 5],
    )


def test_minimal_compatibility_wrapper_matches_canonical() -> None:
    policy = AllocationPolicy("p", [retained()])
    artifact = CloudRequestBuilder().build(task={"task_type": "medical"}, allocated_units=policy.allocated_units)
    observation = CloudObservation.from_request_artifact(
        task={"task_type": "medical"}, artifact=artifact, allocated_units=policy.allocated_units,
    )
    with pytest.warns(DeprecationWarning):
        wrapped = build_minimal_cloud_request(observation, "ignored", allocation_policy=policy)
    assert wrapped == artifact.request_text


def test_source_compatibility_wrapper_matches_canonical() -> None:
    canonical = CloudRequestBuilder().build(
        task={"task_type": "medical"}, allocated_units=[retained()],
        mode=RequestMode.SOURCE_RECONSTRUCTED, original_prompt="fever",
    )
    with pytest.warns(DeprecationWarning):
        wrapped = build_source_reconstructed_cloud_request(
            "fever", {"task_type": "medical"}, [retained()], "ignored",
            return_manifest=True,
        )
    assert isinstance(wrapped, CloudRequestArtifact)
    assert wrapped.request_text == canonical.request_text

