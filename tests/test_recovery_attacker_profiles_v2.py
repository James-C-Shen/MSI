from te_msi.audit.attacker_knowledge import get_attacker_knowledge_profile


def test_v2_profiles_keep_distinct_knowledge_sets():
    calibration = get_attacker_knowledge_profile("medqa_calibration_pool_white_box_v2")
    option = get_attacker_knowledge_profile("medqa_option_aware_white_box_v2")
    masked = get_attacker_knowledge_profile("medqa_masked_locator_white_box_v2")
    assert not calibration.knows_answer_options
    assert option.knows_answer_options
    assert masked.sees_masked_source_locator and masked.locator_mode == "masked_source"
