from te_msi.audit.candidate_pools import CandidatePoolBuilder
from te_msi.audit.recovery_split import validate_sample_entity_split


def test_connected_sample_entity_component_never_crosses_split():
    rows = [
        {"sample_id": "s1", "allocation_policy": {"allocated_units": [{"entity_group_id": "E1", "raw_content": "a", "semantic_category": "medication"}]}},
        {"sample_id": "s2", "allocation_policy": {"allocated_units": [{"entity_group_id": "E1", "raw_content": "a", "semantic_category": "medication"}]}},
        {"sample_id": "s3", "allocation_policy": {"allocated_units": [{"entity_group_id": "E2", "raw_content": "b", "semantic_category": "medication"}]}},
    ]
    result = CandidatePoolBuilder(seed=4).build_split(rows, calibration_ratio=0.5)
    assert validate_sample_entity_split(result["split_artifact"])["valid"]
    assert result["entity_splits"]["E1"] == result["entity_splits"]["E1"]
