from te_msi.baseline.external_delegation import delegation_observation, delegation_policy_from_request


def test_external_delegation_records_local_manifest_and_strategy() -> None:
    units = [{"id": "u1", "raw_content": "Alice", "semantic_category": "person_name"}]
    policy = delegation_policy_from_request(units, "unrelated cloud request", name="all_local")
    allocated = policy["allocated_units"][0]
    assert allocated["action"] == "local"
    assert allocated["metadata"]["transform"]["strategy"] == "local_only"
    observation = delegation_observation({"task_type": "test"}, "", policy)
    assert observation["emission_manifest"][0]["emission_status"] == "local_hidden"
