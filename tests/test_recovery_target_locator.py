from te_msi.audit.target_locator import build_target_locator, validate_target_locator_no_raw_leak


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


def test_locator_validation_fails_closed_when_raw_is_present():
    assert not validate_target_locator_no_raw_leak({"mode": "request_only", "note": "aspirin"}, "aspirin")["passed"]


def test_request_locator_withholds_descriptor_equal_to_raw_target():
    row = {"request_emission_manifest": [{"unit_id": "I1", "emission_status": "emitted"}]}
    unit = {
        "unit_id": "I1", "raw_content": "race", "semantic_category": "race",
        "action": "abstract", "metadata": {"transform": {"strategy": "baseline_llm_abstract"}},
    }
    locator = build_target_locator(row, unit, mode="request_only")
    assert locator["semantic_category"] is None
    assert locator["action"] == "abstract"
    assert validate_target_locator_no_raw_leak(locator, "race")["passed"]
