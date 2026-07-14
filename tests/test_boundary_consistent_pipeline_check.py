from te_msi.audit.boundary_consistency import check_boundary_consistent_pipeline


def _row(entity_direct=1.0):
    mention = {
        "unit_id": "I1", "mention_id": "I1", "entity_group_id": "E_medication_123456789abc",
        "semantic_category": "medication", "action": "retain", "direct_visibility": 1.0,
        "metadata": {"direct_visibility": {"request_boundary_checked": True, "raw_value_found_in_cloud_request": True, "visibility_conflict": False}},
    }
    return {
        "sample_id": "s1", "policy_name": "all_retain", "minimal_cloud_request": "aspirin",
        "allocation_policy": {"allocated_units": [{"unit_id": "I1", "action": "retain", "visible_to_cloud": True, "raw_content": "aspirin", "transformed_content": "aspirin"}]},
        "request_emission_manifest": [{"unit_id": "I1", "emission_status": "emitted", "request_span": [0, 7]}],
        "fast_tie": {"unit_exposures": [mention], "entity_exposures": [{"entity_group_id": mention["entity_group_id"], "semantic_category": "medication", "entity_direct_visibility": entity_direct}]},
        "local_exposure_causes": [],
    }


def test_boundary_checker_passes_consistent_row() -> None:
    result = check_boundary_consistent_pipeline([_row()])
    assert result["status"] == "WARN"  # parser audit omitted
    assert result["hard_failure_count"] == 0


def test_boundary_checker_rejects_non_max_entity_and_unknown_local() -> None:
    row = _row(entity_direct=0.5)
    row["local_exposure_causes"] = [{"unit_id": "I2", "leak_class": "unknown"}]
    result = check_boundary_consistent_pipeline([row])
    assert result["status"] == "FAIL"
    codes = {item["code"] for item in result["hard_failures"]}
    assert "invalid_entity_direct_max" in codes
    assert "hard_local_exposure:unknown" in codes


def test_boundary_checker_rejects_nonzero_no_leak_local_and_unknown_action() -> None:
    row = _row()
    row["policy_name"] = "privacy_first"
    mention = row["fast_tie"]["unit_exposures"][0]
    mention["action"] = "mystery"
    mention["direct_visibility"] = 0.2
    mention["metadata"]["direct_visibility"]["raw_value_found_in_cloud_request"] = False
    row["fast_tie"]["entity_exposures"][0]["entity_direct_visibility"] = 0.2
    row["local_exposure_causes"] = [{"unit_id": "I1", "leak_class": "no_leak"}]
    result = check_boundary_consistent_pipeline([row])
    codes = {item["code"] for item in result["hard_failures"]}
    assert "unknown_action" in codes
    assert "non_leaking_local_direct_not_zero" in codes
