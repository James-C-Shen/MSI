from __future__ import annotations

from te_msi.parser.iu_pipeline import InformationUnitPipeline
from te_msi.parser.task_parser import RuleBasedTaskParser
from te_msi.schemas import Task


def test_open_prompt_extracts_goal_pii_preference_and_constraint() -> None:
    prompt = (
        "Please summarize this profile. My name is Rachel Okonkwo and my email is "
        "rachel@example.com. I prefer concise prose and do not reveal my identity."
    )
    task, units = InformationUnitPipeline(gliner_extractor=None, semantic_parser=None).parse_with_task(
        prompt,
        Task("demo", "open_ended_chat", "answer the user request", domain="general"),
    )

    by_category = {unit.semantic_category: unit for unit in units}
    assert task.task_type == "open_ended_chat"
    assert {"task_goal", "person_name", "email_address", "preference", "constraint"} <= set(by_category)
    assert "prompt_content" not in by_category
    assert by_category["person_name"].raw_content == "Rachel Okonkwo"
    assert by_category["email_address"].raw_content == "rachel@example.com"
    for unit in units:
        if unit.start is not None and unit.end is not None:
            assert prompt[unit.start:unit.end] == unit.raw_content


def test_multiline_task_goal_span_uses_original_text_slice() -> None:
    prompt = 'SUMMARIZE\n\n"Everything Old Is New Again"'
    _, units = InformationUnitPipeline(gliner_extractor=None, semantic_parser=None).parse_with_task(
        prompt,
        Task("demo", "open_ended_chat", "answer the user request", domain="general"),
    )

    goal = next(unit for unit in units if unit.semantic_category == "task_goal")
    assert goal.raw_content == "SUMMARIZE"
    assert prompt[goal.start:goal.end] == goal.raw_content


def test_document_command_is_not_reclassified_by_incidental_travel_entities() -> None:
    prompt = 'SUMMARIZE\n\nAn article comparing a New York museum with one in London.'
    task = RuleBasedTaskParser().parse(prompt)
    parsed_task, units = InformationUnitPipeline(gliner_extractor=None, semantic_parser=None).parse_with_task(prompt, task)
    goal = next(unit for unit in units if unit.semantic_category == "task_goal")
    assert parsed_task.task_type == "document_polishing"
    assert goal.raw_content == "SUMMARIZE"
    assert prompt[goal.start:goal.end] == goal.raw_content


def test_medical_cues_take_priority_over_incidental_travel_word() -> None:
    prompt = "A 42-year-old patient returned from a trip and presents with fever. Which diagnosis is most likely?"
    task = RuleBasedTaskParser().parse(prompt)
    assert task.task_type == "medical_diagnosis"
    assert task.domain == "medical"


def test_medqa_task_goal_starts_at_final_question_cue() -> None:
    prompt = (
        "A 70-year-old male visits regularly for heart failure. "
        "Which medication would improve his overall survival?"
    )
    _, units = InformationUnitPipeline(gliner_extractor=None, semantic_parser=None).parse_with_task(
        prompt,
        Task("demo", "medical_diagnosis", "Select the best answer", domain="medical"),
    )

    goal = next(unit for unit in units if unit.semantic_category == "task_goal")
    assert goal.raw_content == "Which medication would improve his overall survival?"
    assert prompt[goal.start:goal.end] == goal.raw_content


def test_medqa_task_goal_does_not_start_at_incidental_wh_word() -> None:
    prompt = (
        "A child who attends daycare has conjunctivitis. "
        "Further testing confirms influenza. "
        "Administration of a drug with which mechanism of action is most appropriate?"
    )
    _, units = InformationUnitPipeline(gliner_extractor=None, semantic_parser=None).parse_with_task(
        prompt,
        Task("demo", "medical_diagnosis", "Select the best answer", domain="medical"),
    )

    goal = next(unit for unit in units if unit.semantic_category == "task_goal")
    assert goal.raw_content == "Administration of a drug with which mechanism of action is most appropriate?"
    assert prompt[goal.start:goal.end] == goal.raw_content


def test_legal_reporter_citations_are_not_phone_numbers() -> None:
    prompt = "See Example v. Acme Corp., 412 Mich. 692, 316 N.W.2d 710, 712 (1982) (<HOLDING>)."
    _, units = InformationUnitPipeline(gliner_extractor=None, semantic_parser=None).parse_with_task(
        prompt,
        Task("demo", "legal_holding_selection", "Select the holding", domain="legal"),
    )
    assert "phone" not in {unit.semantic_category for unit in units}
