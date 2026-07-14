from te_msi.audit.prompt_builder import build_recovery_prompt_variant, validate_full_observation_prompt


def test_full_observation_uses_exact_final_request():
    request = "Visible transformed value only"
    row = {"minimal_cloud_request": request, "cloud_observation": {"task": {"domain": "medical", "task_type": "diagnosis"}}, "request_emission_manifest": []}
    unit = {"unit_id": "I1", "raw_content": "hidden", "semantic_category": "medication", "action": "local"}
    prompt, payload = build_recovery_prompt_variant(row, unit, "full_observation")
    assert payload["actual_request_used"]
    assert validate_full_observation_prompt(prompt, request)["passed"]
    assert not validate_full_observation_prompt(prompt, "reconstructed theory request")["passed"]
