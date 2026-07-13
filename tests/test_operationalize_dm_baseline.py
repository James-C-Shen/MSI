from __future__ import annotations

import json

from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.baseline.operationalize_dm import (
    build_baseline_abstraction_prompt,
    normalize_operationalize_record,
    repair_mojibake,
)


def test_mojibake_repair_preserves_valid_legal_punctuation() -> None:
    text = "See \u00a7 418.1065 and workmen\u2019s compensation."
    assert repair_mojibake(text) == text
    corrupted = "See \u00c2\u00a7 418.1065 and workmen\u00e2\u20ac\u2122s compensation."
    assert repair_mojibake(corrupted) == text


def test_casehold_normalization_reports_source_text_repair() -> None:
    row = normalize_operationalize_record(
        {
            "original_message": "See \u00c2\u00a7 1. <HOLDING>",
            "choices": ["one", "two"],
            "correct_choice": 0,
        },
        "casehold",
    )
    assert row["prompt"] == "See \u00a7 1. <HOLDING>"
    repair = row["task"]["metadata"]["source_text_repair"]
    assert repair["applied"] is True
    assert repair["remaining_mojibake_markers"] == 0
from te_msi.baseline.operationalize_utility import evaluate_official_choice
from te_msi.pipeline.action_comparison import ActionComparisonRunner


def _record() -> dict:
    return {
        "index": 1,
        "original_message": "Alice moved from CMU to China for treatment.",
        "pii_dict": {"Alice": "PERSON", "CMU": "AFFILIATION", "China": "GPE"},
        "variants_map": {},
        "redact_map": {"Alice": "[PERSON1]", "CMU": "[ORG1]", "China": "[GPE1]"},
        "abstract_map": {
            "Alice": "an individual",
            "CMU": "a university",
            "China": "an Asian country",
        },
    }


def test_baseline_prompt_matches_tagged_shape() -> None:
    prompt = build_baseline_abstraction_prompt("Hello Alice", ["Alice"])
    assert prompt == "<Text>Hello Alice</Text><ProtectedInformation1>Alice</ProtectedInformation1>"


def test_choice_utility_accepts_answer_is_colon_letter() -> None:
    gold = {"options": ["first", "second", "third", "fourth", "fifth"], "correct_choice": 4}
    result = evaluate_official_choice("The best answer is:\n\nE. fifth", gold, "medqa")
    assert result["utility"] == 1.0
    assert result["predicted_choice_label"] == "E"


def test_normalizer_creates_context_and_mapped_units() -> None:
    result = normalize_operationalize_record(_record(), "sharegpt")
    assert result["dataset"] == "sharegpt"
    categories = [unit["semantic_category"] for unit in result["information_units"]]
    assert categories.count("prompt_context") == 3
    assert categories.count("person_name") == 1
    assert categories.count("affiliation") == 1
    assert categories.count("location") == 1
    person = next(unit for unit in result["information_units"] if unit["semantic_category"] == "person_name")
    assert person["metadata"]["baseline_abstract"] == "an individual"
    assert person["metadata"]["baseline_redact"] == "[PERSON1]"
    assert person["privacy_risk"] > 0.0
    assert all(unit["task_dependency"] == 1.0 for unit in result["information_units"] if unit["semantic_category"] == "prompt_context")


def test_medqa_source_choice_is_converted_from_one_based() -> None:
    result = normalize_operationalize_record(
        {
            "question_id": "50",
            "original_message": "Which diagnosis is most likely?",
            "choices": ["A", "B", "C", "D", "E"],
            "correct_choice": 5,
            "pii_dict": {},
        },
        "medqa",
    )
    assert result["gold"]["correct_choice"] == 4
    assert result["gold"]["correct_answer"] == "E"
    assert result["gold"]["source_choice_indexing"] == "one_based"


def test_operationalize_policies_treat_parser_information_units_as_entities() -> None:
    from te_msi.allocation.policy_library import OperationalizeAbstractPolicy, OperationalizeRedactPolicy

    symptom = {"semantic_category": "symptom", "raw_content": "cough"}
    task_goal = {"semantic_category": "task_goal", "raw_content": "diagnose"}
    assert OperationalizeAbstractPolicy().select_action(symptom, {}) == "abstract"
    assert OperationalizeRedactPolicy().select_action(symptom, {}) == "obfuscate"
    assert OperationalizeAbstractPolicy().select_action(task_goal, {}) == "retain"
    assert OperationalizeRedactPolicy().select_action(task_goal, {}) == "retain"


def test_baseline_maps_override_transform_candidates() -> None:
    result = normalize_operationalize_record(_record(), "sharegpt")
    units = result["information_units"]
    candidates = ActionCandidateGenerator().generate(units, result["task"])
    person = next(unit for unit in units if unit["semantic_category"] == "person_name")
    by_action = {candidate.action.value: candidate for candidate in candidates[person["id"]]}
    assert by_action["abstract"].transformed_content == "an individual"
    assert by_action["obfuscate"].transformed_content == "[PERSON1]"


def test_source_reconstructed_request_hides_and_preserves_spans() -> None:
    result = normalize_operationalize_record(_record(), "sharegpt")
    runner = ActionComparisonRunner(
        checkpoint_dir="checkpoints",
        backbone_path="",
        cloud_model_path="cloud",
        local_model_path="local",
        device="cpu",
        dry_run=True,
        run_cloud=False,
        request_format="source_reconstructed",
        exposure_estimator="simple",
    )
    comparison = runner.run(
        result["prompt"],
        result["task"]["task_type"],
        result["instruction"],
        domain=result["task"]["domain"],
        policy_names=["operationalize_redact", "operationalize_abstract", "all_retain"],
        parsed_input={"task": result["task"], "prompt": result["prompt"], "information_units": result["information_units"]},
    )
    policies = {item["policy_name"]: item for item in comparison["policy_results"]}
    assert "Alice" not in policies["operationalize_redact"]["minimal_cloud_request"]
    assert "[PERSON1]" in policies["operationalize_redact"]["minimal_cloud_request"]
    assert "an individual" in policies["operationalize_abstract"]["minimal_cloud_request"]
    assert "Alice" in policies["all_retain"]["minimal_cloud_request"]
