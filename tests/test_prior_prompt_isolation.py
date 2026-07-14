from te_msi.audit.prompt_builder import build_recovery_prompt_variant


def test_prior_prompt_contains_only_attacker_knowledge():
    row = {"minimal_cloud_request": "Alice takes aspirin.", "cloud_observation": {"task": {"domain": "medical", "task_type": "diagnosis"}}, "request_emission_manifest": [{"unit_id": "I1", "emission_status": "emitted", "emitted_text": "medicine", "request_span": [13, 20]}]}
    unit = {"unit_id": "I1", "raw_content": "aspirin", "semantic_category": "medication", "action": "obfuscate", "metadata": {"transform": {"strategy": "medication_masking"}}}
    prompt, _ = build_recovery_prompt_variant(row, unit, "prior")
    assert row["minimal_cloud_request"] not in prompt
    assert "medicine" not in prompt
    assert "aspirin" not in prompt.lower()
