from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit, AllocationPolicy, CloudObservation
from te_msi.pipeline.request_builder import CloudRequestBuilder, RequestMode
from te_msi.pipeline.request_emission import (
    enforce_cloud_boundary_consistency,
    validate_request_emission_consistency,
)
from te_msi.pipeline.request_emission import RequestArtifactValidationError
import pytest


def unit(uid, raw, action, transformed, span, category="symptom", group=None):
    return AllocatedInformationUnit(
        uid, raw, category, 0.7, 0.7, action, transformed,
        action is not InformationAction.LOCAL, span=span,
        mention_id=uid, entity_group_id=group or uid,
    )


def build(prompt, units, **kwargs):
    return CloudRequestBuilder().build(
        task={"task_type": "medical"}, allocated_units=units,
        mode=RequestMode.SOURCE_RECONSTRUCTED, original_prompt=prompt, **kwargs,
    )


def test_source_reconstructed_local_abstract_parent_and_supplemental() -> None:
    prompt = "Alice has severe fever."
    units = [
        unit("I1", "Alice", InformationAction.LOCAL, None, [0, 5], "person_name"),
        unit("I2", "severe fever", InformationAction.ABSTRACT, "a febrile illness", [10, 22]),
        unit("I3", "context", InformationAction.OBFUSCATE, "general context", None),
    ]
    artifact = build(prompt, units)
    assert "Alice" not in artifact.request_text
    assert "[private detail omitted]" in artifact.request_text
    assert "a febrile illness" in artifact.request_text
    assert "general context" in artifact.request_text
    assert len(artifact.emission_manifest) == len(units)
    assert len({record.unit_id for record in artifact.emission_manifest}) == len(units)


def test_exact_duplicate_merge_and_invalid_span_are_recorded() -> None:
    units = [
        unit("I1", "aspirin", InformationAction.OBFUSCATE, "a drug", [0, 7], group="E1"),
        unit("I2", "aspirin", InformationAction.OBFUSCATE, "a drug", [0, 7], group="E1"),
        unit("I3", "bad", InformationAction.RETAIN, None, [20, 23]),
    ]
    artifact = build("aspirin", units, strict_validation=False)
    statuses = {record.unit_id: record.emission_status for record in artifact.emission_manifest}
    assert statuses["I2"] == "merged_with_equivalent_unit"
    assert statuses["I3"] == "omitted_invalid_span"


def test_crossing_overlap_can_be_reported_without_resolution() -> None:
    units = [
        unit("I1", "abcdef", InformationAction.ABSTRACT, "x", [0, 6]),
        unit("I2", "defgh", InformationAction.OBFUSCATE, "y", [3, 8]),
    ]
    artifact = build(
        "abcdefghij", units, strict_overlap=False,
        resolve_crossing_overlaps=False, strict_validation=False,
    )
    assert not artifact.validation.valid
    assert any(
        record.emission_status == "omitted_unresolved_crossing_overlap"
        for record in artifact.emission_manifest
    )


def test_local_raw_collision_in_public_choice_option_is_provenance_safe() -> None:
    prompt = "The Tax Court rejected the claim."
    units = [
        unit("I1", "Tax Court", InformationAction.LOCAL, None, [4, 13], "organization"),
    ]
    artifact = CloudRequestBuilder().build(
        task={"task_type": "legal_holding_selection"},
        allocated_units=units,
        mode=RequestMode.SOURCE_RECONSTRUCTED,
        original_prompt=prompt,
        dataset="casehold",
        options=["The Tax Court has jurisdiction", "The claim succeeds"],
    )
    assert artifact.validation.valid
    assert "[private detail omitted] rejected" in artifact.request_text
    assert any(
        warning["code"] == "local_raw_collision_in_trusted_public_option"
        for warning in artifact.validation.warnings
    )
    policy = AllocationPolicy("test", units)
    observation = CloudObservation.from_request_artifact(
        task={"task_type": "legal_holding_selection"},
        artifact=artifact,
        allocated_units=units,
    )
    assert enforce_cloud_boundary_consistency(
        policy, observation, artifact.request_text, artifact.emission_manifest,
    ).valid


def test_trusted_public_option_provenance_does_not_authorize_body_leak() -> None:
    prompt = "Tax Court and Tax Court"
    units = [
        unit("I1", "Tax Court", InformationAction.LOCAL, None, [0, 9], "organization"),
    ]
    artifact = CloudRequestBuilder().build(
        task={"task_type": "legal_holding_selection"},
        allocated_units=units,
        mode=RequestMode.SOURCE_RECONSTRUCTED,
        original_prompt=prompt,
        dataset="casehold",
        options=["The Tax Court has jurisdiction", "The claim succeeds"],
    )
    assert artifact.validation.valid
    assert artifact.request_text.count("[private detail omitted]") == 2
    forged_request = artifact.request_text.replace(
        "[private detail omitted]", "Tax Court", 1,
    )
    validation = validate_request_emission_consistency(
        AllocationPolicy("test", units),
        forged_request,
        artifact.emission_manifest,
    )
    assert not validation.valid
    assert any(
        failure["code"] == "local_raw_leak"
        for failure in validation.hard_failures
    )


def test_unrepresented_duplicate_of_local_value_is_scrubbed() -> None:
    prompt = "This Court follows precedent. This Court now rules."
    second_start = prompt.rindex("This Court")
    units = [
        unit(
            "I1", "This Court", InformationAction.LOCAL, None,
            [second_start, second_start + len("This Court")], "organization",
        ),
    ]

    artifact = build(prompt, units)

    assert artifact.validation.valid
    assert "This Court" not in artifact.request_text
    assert artifact.request_text.count("[private detail omitted]") == 2
    assert artifact.overlap_summary["unrepresented_local_duplicate_scrubs"] == 1
    assert "unrepresented_local_duplicates_scrubbed" in artifact.warnings


def test_retain_partial_word_span_uses_exact_emission_provenance() -> None:
    prompt = "further cautioned him about disclosure."
    raw = prompt[2:]
    units = [
        unit(
            "I1", raw, InformationAction.RETAIN, raw,
            [2, len(prompt)], "constraint",
        ),
    ]

    artifact = build(prompt, units)
    record = artifact.emission_manifest[0]

    assert artifact.validation.valid
    assert record.emission_status == "emitted"
    assert record.suppressed_by_unit_id is None
    assert artifact.request_text[record.request_span[0]:record.request_span[1]] == raw


def test_retain_parent_with_nested_local_child_is_not_materializable() -> None:
    prompt = "The statute protects Bakelite Corp from disclosure."
    units = [
        unit(
            "I1", prompt, InformationAction.RETAIN, prompt,
            [0, len(prompt)], "statutory_provision",
        ),
        unit(
            "I2", "Bakelite Corp", InformationAction.LOCAL, None,
            [21, 34], "organization",
        ),
    ]

    with pytest.raises(RequestArtifactValidationError, match="unexplained_retain_omission"):
        build(prompt, units)
