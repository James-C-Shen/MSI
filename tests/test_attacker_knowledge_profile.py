from te_msi.audit.attacker_knowledge import get_attacker_knowledge_profile

def test_default_profile_is_explicit_closed_set_white_box():
    profile=get_attacker_knowledge_profile()
    assert profile.white_box and profile.sees_actual_cloud_request
    assert profile.candidate_pool_source_split=="calibration"
    assert profile.target_injection_for_evaluation
    assert profile.knowledge_summary()["max_candidates"]==16
