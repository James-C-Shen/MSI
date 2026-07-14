from te_msi.audit.prompt_builder import build_recovery_prompt_variant


def test_target_prompt_contains_only_current_emitted_representation():
    row = {"minimal_cloud_request": "Alice takes aspirin.", "cloud_observation": {"task": {"domain": "medical", "task_type": "diagnosis"}}, "request_emission_manifest": [{"unit_id": "I1", "emission_status": "emitted", "emitted_text": "medicine", "request_span": [13, 20]}, {"unit_id": "I2", "emission_status": "emitted", "emitted_text": "person", "request_span": [0, 5]}]}
    unit = {"unit_id": "I1", "raw_content": "aspirin", "semantic_category": "medication", "action": "obfuscate", "metadata": {"transform": {"strategy": "medication_masking"}}}
    prompt, _ = build_recovery_prompt_variant(row, unit, "target_channel")
    assert "medicine" in prompt
    assert "person" not in prompt
    assert "Alice takes aspirin." not in prompt
