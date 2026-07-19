import json

from te_msi.audit.io_utils import assert_no_gold_leakage, build_recovery_dataset


def _row():
    units = [{"unit_id": "u1", "entity_group_id": "g1", "semantic_category": "person_name", "raw_content": "Alice", "action": "local", "transformed_content": None}]
    return {"sample_id": "s1", "dataset": "x", "prompt": "Alice needs help", "minimal_cloud_request": "[private detail omitted] needs help", "task": {"domain": "general"}, "allocation_policy": {"allocated_units": units}, "cloud_observation": {"emission_manifest": [{**units[0], "emitted_text": "[private detail omitted]"}]}}


def test_attack_inputs_do_not_contain_gold_fields_and_local_is_null():
    attacks, gold, skipped = build_recovery_dataset([_row()])
    assert not skipped and gold[0]["gold_values"] == ["Alice"]
    assert_no_gold_leakage(attacks)
    serialized = json.dumps(attacks)
    for key in ('"raw_value"', '"raw_content"', '"gold_values"', '"original_prompt"'):
        assert key not in serialized
    span = next(item for item in attacks if item["attack_type"] == "span_wise")
    assert span["targets"][0]["replacement"] is None


def test_minimized_input_does_not_receive_original_prompt():
    attacks, _, _ = build_recovery_dataset([_row()])
    minimized = next(item for item in attacks if item["condition"] == "minimized" and item["attack_type"] == "type_wise")
    assert minimized["text"] == "[private detail omitted] needs help"

