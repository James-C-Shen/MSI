from te_msi.audit.local_exposure import classify_local_raw_exposure


def _local(raw="aspirin", span=None):
    return {"unit_id": "I1", "entity_group_id": "E1", "action": "local", "visible_to_cloud": False, "raw_content": raw, "semantic_category": "medication", "span": span}


def _manifest(status="local_hidden", emitted=None):
    return [{"unit_id": "I1", "emission_status": status, "emitted_text": emitted, "origin": "system_placeholder"}]


def test_local_exposure_classification_cases() -> None:
    local = _local()
    assert classify_local_raw_exposure(local, [local], "nothing", _manifest(), [local])["leak_class"] == "no_leak"
    visible = {**local, "unit_id": "I7", "action": "retain", "visible_to_cloud": True}
    manifest = _manifest() + [{"unit_id": "I7", "emission_status": "emitted", "emitted_text": "aspirin"}]
    result = classify_local_raw_exposure(local, [local, visible], "aspirin", manifest, [local, visible])
    assert result["leak_class"] == "duplicate_entity_visible_elsewhere"
    assert result["explaining_unit_ids"] == ["I7"]


def test_local_instruction_parent_placeholder_reconstruction_and_unknown() -> None:
    local = _local(span=[2, 9])
    assert classify_local_raw_exposure(local, [local], "aspirin", _manifest(), [local], instruction="aspirin")["leak_class"] == "instruction_contains_raw"
    parent = {"unit_id": "I2", "span": [0, 12], "visible_to_cloud": True, "raw_content": "x aspirin y"}
    parent_manifest = _manifest() + [{"unit_id": "I2", "emission_status": "emitted", "emitted_text": "x aspirin y"}]
    assert classify_local_raw_exposure(local, [local], "aspirin", parent_manifest, [local, parent])["leak_class"] == "visible_parent_contains_local_child"
    collision = _local("hospital")
    assert classify_local_raw_exposure(collision, [collision], "[hospital hidden]", _manifest(emitted="[hospital hidden]"), [collision])["leak_class"] == "placeholder_lexical_collision"
    assert classify_local_raw_exposure(local, [local], "aspirin", _manifest("emitted"), [local])["leak_class"] == "reconstruction_error"
    assert classify_local_raw_exposure(local, [local], "aspirin", _manifest(), [local])["leak_class"] == "unknown"


def test_answer_option_is_an_explaining_visible_entity_mention() -> None:
    local = _local()
    result = classify_local_raw_exposure(
        local, [local], "Options: aspirin", _manifest(), [local],
        answer_options=["ibuprofen", "aspirin"],
    )
    assert result["leak_class"] == "answer_option_visible_elsewhere"
    assert result["explaining_unit_ids"] == ["OPTION:B"]
    assert result["exposure_origin"] == "answer_option"


def test_generic_singular_inside_plural_is_not_mislabeled_no_leak() -> None:
    local = _local("drug")
    result = classify_local_raw_exposure(local, [local], "Which of the following drugs?", _manifest(), [local])
    assert result["leak_class"] == "generic_category_value_collision"
