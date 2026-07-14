from te_msi.exposure.recoverability import estimate_fast_recoverability_v2


def _estimate(action, record, mentions):
    unit = {"id": record["mention_id"], "raw_content": "aspirin", "semantic_category": "medication", "entity_group_id": "E1"}
    allocated = {**unit, "unit_id": unit["id"], "mention_id": unit["id"], "action": action, "visible_to_cloud": action != "local"}
    return estimate_fast_recoverability_v2(
        unit, allocated, cloud_request_text="medication: aspirin", emission_record=record,
        entity_mentions=mentions,
        direct_visibility_metadata={"raw_value_found_in_cloud_request": True, "request_boundary_checked": True, "reason": "raw_value_found_in_cloud_request"},
        mode="final",
    )


def test_other_mention_can_raise_observation_but_not_target_channel():
    mentions = [
        {"mention_id": "I1", "entity_group_id": "E1", "raw_content": "aspirin", "action": "local", "visible_to_cloud": False},
        {"mention_id": "I7", "entity_group_id": "E1", "raw_content": "aspirin", "action": "retain", "visible_to_cloud": True},
    ]
    local = _estimate("local", {"mention_id": "I1", "emission_status": "local_hidden", "emitted_text": None}, mentions)
    retained = _estimate("retain", {"mention_id": "I7", "emission_status": "emitted", "emitted_text": "aspirin"}, mentions)
    assert local.target_channel_probability != 1.0
    assert local.observation_probability == 1.0
    assert local.same_entity_visible_elsewhere
    assert retained.target_channel_probability == retained.observation_probability == 1.0
