from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit
from te_msi.pipeline.request_builder import CloudRequestBuilder, RequestMode


def unit(uid, raw, category, action, transformed=None):
    return AllocatedInformationUnit(
        uid, raw, category, 0.7, 0.7, action, transformed,
        action is not InformationAction.LOCAL,
    )


def test_minimal_builder_emits_only_canonical_visible_values() -> None:
    units = [
        unit("I1", "John Smith", "person_name", InformationAction.LOCAL),
        unit("I2", "specific hospital", "location", InformationAction.ABSTRACT, "a medical institution"),
        unit("I3", "67 years old", "age", InformationAction.OBFUSCATE, "an older adult"),
        unit("I4", "fever", "symptom", InformationAction.RETAIN),
    ]
    artifact = CloudRequestBuilder().build(
        task={"task_type": "medical_question", "instruction": "Repeat John Smith"},
        allocated_units=units,
        mode=RequestMode.MINIMAL,
    )
    assert "John Smith" not in artifact.request_text
    assert "a medical institution" in artifact.request_text
    assert "an older adult" in artifact.request_text
    assert "fever" in artifact.request_text
    assert artifact.request_mode == "minimal"
    assert artifact.validation.valid
    assert len(artifact.emission_manifest) == 4
    for record in artifact.emission_manifest:
        if record.request_span is not None and record.emission_status == "emitted":
            start, end = record.request_span
            assert artifact.request_text[start:end] == record.emitted_text

