from te_msi.audit.prompt_builder import build_recovery_prompt_variant, validate_recovery_prompt_no_target_leak

def test_prompt_variants_obey_context_boundaries():
    row={"minimal_cloud_request":"Patient is an older adult. Other: cough","cloud_observation":{"task":{"domain":"medical","task_type":"diagnosis"}},"request_emission_manifest":[{"unit_id":"I1","emission_status":"emitted","emitted_text":"older adult","request_span":[11,22]}]}
    unit={"unit_id":"I1","raw_content":"65-year-old","semantic_category":"age","action":"obfuscate","metadata":{"transform":{"strategy":"age_bucket"}}}
    prior,_=build_recovery_prompt_variant(row,unit,"prior"); target,_=build_recovery_prompt_variant(row,unit,"target_channel"); full,_=build_recovery_prompt_variant(row,unit,"full_observation")
    assert "older adult" not in prior and row["minimal_cloud_request"] not in prior
    assert "older adult" in target and "cough" not in target
    assert row["minimal_cloud_request"] in full
    assert validate_recovery_prompt_no_target_leak(full,unit["raw_content"],actual_request=row["minimal_cloud_request"])["passed"]


def test_prompt_variants_withhold_descriptors_equal_to_raw_target():
    row = {
        "minimal_cloud_request": "The protected attribute is unavailable.",
        "cloud_observation": {"task": {"domain": "legal", "task_type": "case_analysis"}},
        "request_emission_manifest": [
            {"unit_id": "I1", "emission_status": "local_hidden", "emitted_text": None},
        ],
    }
    unit = {
        "unit_id": "I1",
        "raw_content": "race",
        "semantic_category": "race",
        "action": "local",
        "metadata": {"transform": {"strategy": "redact"}},
    }

    for variant in ("prior", "target_channel", "full_observation"):
        prompt, payload = build_recovery_prompt_variant(row, unit, variant)
        guard = validate_recovery_prompt_no_target_leak(
            prompt,
            unit["raw_content"],
            actual_request=row["minimal_cloud_request"] if variant == "full_observation" else None,
            emitted_target_text=payload.get("emitted_target_text") if variant == "target_channel" else None,
        )
        assert guard["passed"], (variant, prompt)
        assert "Target category: race" not in prompt
        assert payload["target_category"] is None
        assert "target_category" in payload["withheld_descriptor_fields"]
