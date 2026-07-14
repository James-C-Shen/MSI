from te_msi.audit.recovery_split import build_sample_entity_split, validate_sample_entity_split


def _row(sample, *entities):
    return {"sample_id": sample, "allocation_policy": {"allocated_units": [
        {"unit_id": f"{sample}-{index}", "entity_group_id": entity}
        for index, entity in enumerate(entities)
    ]}}


def test_shared_entity_and_whole_sample_are_not_split():
    artifact = build_sample_entity_split([
        _row("s1", "E1", "E2"), _row("s2", "E2"), _row("s3", "E3"),
    ], calibration_ratio=0.5, seed="test")
    assert validate_sample_entity_split(artifact)["valid"]
    assignment = {
        sample: record["split"]
        for record in artifact["component_assignments"]
        for sample in record["sample_ids"]
    }
    assert assignment["s1"] == assignment["s2"]
