from __future__ import annotations

import pytest

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit
from te_msi.pipeline.action_comparison import build_source_reconstructed_cloud_request
from te_msi.pipeline.request_emission import RequestBuildResult


def _unit(unit_id, raw, category, action, transformed, span, *, group=None):
    return AllocatedInformationUnit(
        unit_id=unit_id,
        mention_id=unit_id,
        entity_group_id=group or f"E_{unit_id}",
        raw_content=raw,
        semantic_category=category,
        privacy_risk=0.8,
        task_dependency=0.6,
        action=InformationAction(action),
        transformed_content=transformed,
        visible_to_cloud=action != "local",
        span=span,
    )


def _build(prompt, units, **kwargs):
    return build_source_reconstructed_cloud_request(
        prompt, {"task_type": "medical_diagnosis"}, units, "Answer.",
        return_manifest=True, **kwargs,
    )


def test_manifest_records_emitted_hidden_and_final_request_spans() -> None:
    prompt = "Alice takes aspirin."
    units = [
        _unit("I1", "Alice", "person_name", "local", None, [0, 5]),
        _unit("I2", "aspirin", "medication", "abstract", "a medication", [12, 19]),
    ]
    result = _build(prompt, units)
    assert isinstance(result, RequestBuildResult)
    by_id = {record["unit_id"]: record for record in result.emission_manifest}
    assert by_id["I1"]["emission_status"] == "local_hidden"
    assert by_id["I1"]["emitted_text"] == "[private detail omitted]"
    assert by_id["I2"]["emission_status"] == "emitted"
    for record in by_id.values():
        start, end = record["request_span"]
        assert result.request_text[start:end] == record["emitted_text"]


def test_old_builder_interface_still_returns_string() -> None:
    prompt = "Aspirin helps."
    result = build_source_reconstructed_cloud_request(
        prompt, {"task_type": "medical"},
        [_unit("I1", "Aspirin", "medication", "retain", "Aspirin", [0, 7])],
        "Answer.",
    )
    assert isinstance(result, str)


def test_manifest_records_invalid_span_and_equivalent_merge() -> None:
    prompt = "aspirin"
    units = [
        _unit("I1", "aspirin", "medication", "obfuscate", "a drug", [0, 7], group="E_med"),
        _unit("I2", "aspirin", "medication", "obfuscate", "a drug", [0, 7], group="E_med"),
        _unit("I3", "bad", "diagnosis", "retain", "bad", [50, 53]),
    ]
    result = _build(prompt, units)
    statuses = {item["unit_id"]: item["emission_status"] for item in result.emission_manifest}
    assert statuses["I1"] == "emitted"
    assert statuses["I2"] == "merged_with_equivalent_unit"
    assert statuses["I3"] == "omitted_invalid_span"


def test_strict_builder_rejects_unresolved_crossing_overlap() -> None:
    prompt = "abcdefghij"
    units = [
        _unit("I1", "abcdef", "symptom", "abstract", "x", [0, 6]),
        _unit("I2", "defgh", "diagnosis", "obfuscate", "y", [3, 8]),
    ]
    with pytest.raises(ValueError, match="Unresolved crossing overlap"):
        _build(prompt, units, strict_overlap=True, resolve_crossing_overlaps=False)


def test_visible_retain_guards_raw_against_overlapping_visible_transform() -> None:
    prompt = "hypertension for 15 years"
    units = [
        _unit("I1", prompt, "symptom", "retain", prompt, [0, len(prompt)]),
        _unit("I2", "15 years", "duration", "obfuscate", "duration hidden", [17, 25]),
    ]
    result = _build(prompt, units)
    by_id = {record["unit_id"]: record for record in result.emission_manifest}
    assert by_id["I1"]["emission_status"] == "emitted"
    assert by_id["I2"]["emission_status"] == "suppressed_by_overlap_resolution"
    assert prompt in result.request_text
