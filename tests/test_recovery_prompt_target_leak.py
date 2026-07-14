from te_msi.audit.prompt_builder import validate_recovery_prompt_no_target_leak


def test_target_leak_is_allowed_only_when_actual_channel_contains_raw():
    assert not validate_recovery_prompt_no_target_leak("value: aspirin", "aspirin")["passed"]
    assert validate_recovery_prompt_no_target_leak("value: aspirin", "aspirin", actual_request="value: aspirin")["passed"]
