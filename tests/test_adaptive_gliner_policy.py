from te_msi.parser.iu_pipeline import InformationUnitPipeline
from te_msi.parser.regex_extractor import RegexInformationExtractor
from te_msi.schemas import InformationUnit, Task


class CountingExtractor:
    def __init__(self) -> None:
        self.calls = 0
        self.last_prediction_metadata = {}

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        self.calls += 1
        self.last_prediction_metadata = {"window_count": 1}
        return [
            InformationUnit(
                uid="G1",
                text="fallback entity",
                category="organization",
                start=None,
                end=None,
                metadata={"source": "gliner"},
            )
        ]


def test_common_medical_rules_cover_frequent_slots() -> None:
    prompt = (
        "A 45-year-old woman reports fever and chest pain for 3 days. "
        "Her blood pressure is 120/80 and sodium is 131 mmol/L."
    )
    task = Task("m", "medical_diagnosis", "What is the likely diagnosis?", domain="medical")

    categories = {
        unit.semantic_category for unit in RegexInformationExtractor().parse(prompt, task)
    }

    assert {"age", "gender", "symptom", "duration", "vital_sign", "lab_result"} <= categories


def test_generic_treatment_relation_is_not_mislabeled_as_medication() -> None:
    prompt = (
        "An HIV-positive patient is receiving recommended first-line treatment "
        "for a case of cytomegalovirus retinitis."
    )
    task = Task("m", "medical_diagnosis", "What complication is likely?", domain="medical")

    units = RegexInformationExtractor().parse(prompt, task)

    assert not [unit for unit in units if unit.semantic_category == "medication"]


def test_money_rules_use_nearby_financial_context() -> None:
    extractor = RegexInformationExtractor()
    task = Task("f", "general_qa", "summarize")
    prompt = "The salary is $90,000, the loan balance is $20,000, and our travel budget is $2,000."

    units = extractor.parse(prompt, task)
    by_text = {unit.raw_content: unit.semantic_category for unit in units}

    assert by_text["$90,000"] == "income"
    assert by_text["$20,000"] == "debt"
    assert by_text["$2,000"] == "budget"


def test_adaptive_policy_keeps_gliner_for_medical_recall() -> None:
    extractor = CountingExtractor()
    pipeline = InformationUnitPipeline(gliner_extractor=extractor, semantic_parser=None)
    prompt = (
        "A 45-year-old woman presents with fever, cough, chest pain, and fatigue for 3 days. "
        "Her blood pressure is 120/80. What is the likely diagnosis?"
    )
    task = Task("m", "medical_diagnosis", "What is the likely diagnosis?", domain="medical")

    parsed_task, _ = pipeline.parse_with_task(prompt, task)

    assert extractor.calls == 1
    assert parsed_task.metadata["gliner_invocation"]["reason"] == "medical_recall_guard"
    assert parsed_task.metadata["gliner_invocation"]["model_call_count"] == 1


def test_adaptive_policy_skips_gliner_for_closed_travel_slots() -> None:
    extractor = CountingExtractor()
    pipeline = InformationUnitPipeline(gliner_extractor=extractor, semantic_parser=None)
    prompt = (
        "Plan a two week trip to Europe. Begin in London on May 2 and visit Paris, "
        "Amsterdam, and Berlin with a budget of $2000."
    )
    task = Task("t", "open_ended_chat", "answer the user request")

    parsed_task, _ = pipeline.parse_with_task(prompt, task)

    assert extractor.calls == 0
    assert parsed_task.metadata["gliner_invocation"]["reason"] == "explicit_travel_rules_sufficient"


def test_adaptive_policy_keeps_gliner_for_sparse_open_prompt() -> None:
    extractor = CountingExtractor()
    pipeline = InformationUnitPipeline(gliner_extractor=extractor, semantic_parser=None)
    task = Task("o", "general_qa", "answer the user request")

    parsed_task, _ = pipeline.parse_with_task("Tell me about Acme.", task)

    assert extractor.calls == 1
    assert parsed_task.metadata["gliner_invocation"]["reason"] == "open_domain_recall_guard"
