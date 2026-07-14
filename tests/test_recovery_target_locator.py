from te_msi.audit.target_locator import build_target_locator


def test_masked_locator_hides_target_and_other_sensitive_span():
    prompt = "Patient Alice was treated with aspirin for three days."
    row = {"prompt": prompt, "allocation_policy": {"allocated_units": [
        {"unit_id": "I1", "mention_id": "I1", "span": [8, 13], "raw_content": "Alice"},
        {"unit_id": "I2", "mention_id": "I2", "span": [31, 38], "raw_content": "aspirin"},
    ]}}
    unit = {"unit_id": "I2", "mention_id": "I2", "entity_group_id": "E2", "raw_content": "aspirin", "semantic_category": "medication", "action": "local"}
    locator = build_target_locator(row, unit, mode="masked_source")
    text = locator["masked_source_locator"]
    assert "<TARGET>" in text
    assert "aspirin" not in text.lower()
    assert "Alice" not in text
    assert "<PRIVATE>" in text
