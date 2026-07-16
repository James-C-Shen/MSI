from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit, CloudObservation
from te_msi.pipeline.request_builder import CloudRequestBuilder, RequestMode


def unit(uid, raw, action, transformed, span):
    return AllocatedInformationUnit(
        uid, raw, "duration" if uid == "I2" else "symptom", 0.8, 0.8,
        action, transformed, True, span=span,
    )


def test_observation_uses_overlap_resolved_emissions() -> None:
    prompt = "hypertension for 15 years"
    units = [
        unit("I1", prompt, InformationAction.RETAIN, None, [0, len(prompt)]),
        unit("I2", "15 years", InformationAction.OBFUSCATE, "duration hidden", [17, 25]),
    ]
    artifact = CloudRequestBuilder().build(
        task={"task_type": "medical"}, allocated_units=units,
        mode=RequestMode.SOURCE_RECONSTRUCTED, original_prompt=prompt,
    )
    observation = CloudObservation.from_request_artifact(
        task={"task_type": "medical"}, artifact=artifact, allocated_units=units,
    )
    child = next(record for record in artifact.emission_manifest if record.unit_id == "I2")
    assert child.emission_status == "suppressed_by_overlap_resolution"
    assert {item["id"] for item in observation.visible_information_units} == {"I1"}
    assert observation.request_text == artifact.request_text
    assert observation.request_hash == artifact.request_hash


def test_duplicate_merge_is_counted_once() -> None:
    units = [
        unit("I1", "fever", InformationAction.RETAIN, None, [0, 5]),
        unit("I2", "fever", InformationAction.RETAIN, None, [0, 5]),
    ]
    artifact = CloudRequestBuilder().build(
        task={"task_type": "medical"}, allocated_units=units,
        mode=RequestMode.SOURCE_RECONSTRUCTED, original_prompt="fever",
    )
    observation = CloudObservation.from_request_artifact(
        task={"task_type": "medical"}, artifact=artifact, allocated_units=units,
    )
    assert len(observation.visible_information_units) == 1
    assert observation.metadata["num_unique_emissions"] == 1

