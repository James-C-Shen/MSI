from te_msi.pipeline.request_emission import validate_request_emission_consistency


def _policy(action="retain", raw="aspirin", transformed="aspirin"):
    return {"allocated_units": [{
        "unit_id": "I1", "mention_id": "I1", "entity_group_id": "E1",
        "action": action, "visible_to_cloud": action != "local",
        "raw_content": raw, "transformed_content": transformed,
    }]}


def _record(status="emitted", action="retain", transformed="aspirin"):
    return [{
        "unit_id": "I1", "action": action, "visible_to_cloud": True,
        "transformed_content": transformed, "emission_status": status,
        "request_span": [0, 7], "emitted_text": "aspirin",
    }]


def test_retain_emitted_and_present_passes() -> None:
    result = validate_request_emission_consistency(_policy(), "aspirin", _record())
    assert result["valid"]
    assert result["summary"]["unexplained_retain_omissions"] == 0


def test_retain_merged_and_present_passes() -> None:
    policy = _policy()
    policy["allocated_units"].append({
        **policy["allocated_units"][0], "unit_id": "I2", "mention_id": "I2",
    })
    records = _record("merged_with_equivalent_unit")
    records[0]["merged_into_unit_id"] = "I2"
    records.append({
        **records[0], "unit_id": "I2", "emission_status": "emitted",
        "merged_into_unit_id": None,
    })
    result = validate_request_emission_consistency(policy, "aspirin", records)
    assert result["valid"]


def test_retain_missing_or_false_emitted_is_hard_failure() -> None:
    for status in ("suppressed_by_overlap_resolution", "emitted"):
        result = validate_request_emission_consistency(_policy(), "no value", _record(status))
        assert not result["valid"]
        assert result["summary"]["unexplained_retain_omissions"] == 1


def test_visible_transform_requires_emission_or_explanation() -> None:
    policy = _policy("abstract", transformed="a medication")
    emitted = _record(action="abstract", transformed="a medication")
    emitted[0].update(request_span=[0, 12], emitted_text="a medication")
    assert validate_request_emission_consistency(policy, "a medication", emitted)["valid"]
    failed = validate_request_emission_consistency(
        policy, "nothing", _record("omitted_request_builder_error", "abstract", "a medication")
    )
    assert not failed["valid"]
    assert failed["summary"]["unexplained_visible_omissions"] == 1


def test_suppression_requires_existing_representative() -> None:
    policy = _policy("abstract", transformed="a medication")
    result = validate_request_emission_consistency(
        policy,
        "nothing",
        _record("suppressed_by_overlap_resolution"),
    )
    assert not result["valid"]
    assert any(item["code"] == "invalid_representative_reference" for item in result["hard_failures"])
