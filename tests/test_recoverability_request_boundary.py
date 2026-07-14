import pytest
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.recoverability import estimate_fast_recoverability_v2


def _allocated(action="local", strategy="local_only", transformed=None, exact=False):
    return {"unit_id":"I1","mention_id":"I1","action":action,"visible_to_cloud":action!="local","transformed_content":transformed,"metadata":{"transform":{"strategy":strategy,"preserves_exact_value":exact}}}


def test_local_raw_actual_leak_is_one_and_safe_bool_strings_are_false():
    unit={"raw_content":"aspirin","semantic_category":"medication"}
    for false_value in ("false","False","0","no",False):
        allocated=_allocated(); allocated["visible_to_cloud"]=false_value
        result=estimate_fast_recoverability_v2(unit,allocated,cloud_request_text="request contains aspirin")
        assert result.observation_probability==1.0
        assert result.source=="deterministic_actual_request_visibility"


def test_hidden_local_is_proxy_not_action_hardcoded_zero():
    result=estimate_fast_recoverability_v2({"raw_content":"aspirin"},_allocated(),cloud_request_text="hidden")
    assert result.observation_probability==0.05
    assert result.source=="local_hidden_request_aware_proxy"
    assert not result.calibrated


def test_retain_and_exact_omitted_are_not_deterministic():
    manifest={"emission_status":"omitted_invalid_span"}
    retain=estimate_fast_recoverability_v2({"raw_content":"65"},_allocated("retain","raw_content","65"),cloud_request_text="nothing",emission_record=manifest)
    exact=estimate_fast_recoverability_v2({"raw_content":"65"},_allocated("obfuscate","preserve_negated_phrase_for_safety","65",True),cloud_request_text="nothing",emission_record=manifest)
    assert retain.observation_probability < 1 and "retain_not_observed_in_request" in retain.warnings
    assert exact.observation_probability < 1 and "exact_preserving_not_observed_in_request" in exact.warnings


def test_unknown_action_policy_can_error():
    config=FastTIEConfig(recoverability_unknown_strategy_policy="error")
    with pytest.raises(ValueError,match="unknown_action"):
        estimate_fast_recoverability_v2({"raw_content":"x"},_allocated("teleport"),cloud_request_text="",config=config)
