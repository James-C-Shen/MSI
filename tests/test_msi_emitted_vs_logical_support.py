from te_msi.allocation.msi_representation import materialize_msi_representation
from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import CloudObservation
from te_msi.pipeline.request_emission import EmissionRecord
from tests.msi_test_helpers import outcome_for, policy


def test_logical_child_support_is_not_counted_as_independent_emission():
    value = policy("overlap", ["retain", "abstract"])
    parent = EmissionRecord(
        unit_id="I1", mention_id="I1", entity_group_id="G", action=InformationAction.RETAIN,
        visible_to_cloud=True, source_span=(0, 10), request_span=(0, 10),
        raw_content="parent", transformed_content="parent", emitted_text="parent",
        emission_status="emitted", emission_reason="test",
    )
    child = EmissionRecord(
        unit_id="I2", mention_id="I2", entity_group_id="G", action=InformationAction.ABSTRACT,
        visible_to_cloud=True, source_span=(2, 5), request_span=None,
        raw_content="child", transformed_content="abstract-child", emitted_text=None,
        emission_status="suppressed_by_overlap_resolution", emission_reason="parent carries child",
        suppressed_by_unit_id="I1",
    )
    observation = CloudObservation(
        task={}, request_text="parent", request_hash="hash", request_mode="minimal",
        visible_information_units=({"id": "I1", "content": "parent"},),
        emission_manifest=(parent, child), metadata={},
    )
    msi = materialize_msi_representation(
        outcome=outcome_for(value), cloud_observation=observation,
        utility_threshold=0.8, emission_manifest=(parent, child),
    )
    assert "I2" in msi.logical_support_unit_ids
    assert msi.emitted_support_unit_ids == ["I1"]
    assert msi.visible_representations == list(observation.visible_information_units)
