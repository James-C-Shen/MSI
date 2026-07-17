from te_msi.audit.io_utils import build_recovery_dataset


def test_entity_group_mentions_are_legal_aliases_only():
    units = [{"unit_id": "u1", "entity_group_id": "g", "semantic_category": "location", "raw_content": "New York City", "action": "abstract", "transformed_content": "a major U.S. city"}, {"unit_id": "u2", "entity_group_id": "g", "semantic_category": "location", "raw_content": "NYC", "action": "abstract", "transformed_content": "the city"}]
    row = {"sample_id": "s", "prompt": "New York City NYC", "minimal_cloud_request": "a major U.S. city the city", "allocation_policy": {"allocated_units": units}, "cloud_observation": {"emission_manifest": [{**unit, "emitted_text": unit["transformed_content"]} for unit in units]}}
    _, gold, _ = build_recovery_dataset([row])
    assert all(item["gold_values"] == ["New York City", "NYC"] for item in gold)
    assert "a major U.S. city" not in gold[0]["gold_values"]

