import unittest

from te_msi import Task
from te_msi.parser.gliner_extractor import GLiNERCandidateExtractor
from te_msi.parser.ner_llm_parser import NERLLMInformationParser


class FakeGLiNERModel:
    def predict_entities(self, text, labels, threshold=0.5):
        return [
            {"text": "Alice", "label": "person", "start": 0, "end": 5, "score": 0.92},
            {"text": "50,000 USD", "label": "asset", "start": 10, "end": 20, "score": 0.88},
            {"text": "low risk", "label": "risk preference", "start": 35, "end": 43, "score": 0.81},
        ]


class EmptyLLMClient:
    def __init__(self):
        self.prompt = ""

    def generate(self, prompt: str) -> str:
        self.prompt = prompt
        return """
        {
          "task": {"task_type": "financial_advice", "instruction": "give investment advice"},
          "information_units": []
        }
        """


class GLiNERCandidateExtractorTests(unittest.TestCase):
    def test_gliner_entities_are_converted_to_information_units(self):
        task = Task("demo", "financial_advice", "give investment advice")
        extractor = GLiNERCandidateExtractor(model=FakeGLiNERModel(), labels=["person", "asset", "risk preference"])

        units = extractor.parse("Alice has 50,000 USD and prefers low risk.", task)

        self.assertEqual(
            [(unit.uid, unit.raw_content, unit.semantic_category) for unit in units],
            [
                ("I1", "Alice", "person"),
                ("I2", "50,000 USD", "asset"),
                ("I3", "low risk", "risk preference"),
            ],
        )
        self.assertTrue(all(unit.privacy_risk == 0.0 for unit in units))
        self.assertTrue(all(unit.task_dependency == 0.0 for unit in units))

    def test_ner_llm_parser_uses_gliner_candidates_when_llm_misses_units(self):
        task = Task("demo", "general_qa", "answer the user request")
        llm_client = EmptyLLMClient()
        extractor = GLiNERCandidateExtractor(model=FakeGLiNERModel(), labels=["person", "asset", "risk preference"])

        parsed_task, units = NERLLMInformationParser(
            llm_client=llm_client,
            candidate_extractor=extractor,
        ).parse_with_task("Alice has 50,000 USD and prefers low risk.", task)

        self.assertEqual(parsed_task.task_type, "financial_advice")
        self.assertIn('"text": "Alice"', llm_client.prompt)
        self.assertEqual([unit.raw_content for unit in units], ["Alice", "50,000 USD", "low risk"])


if __name__ == "__main__":
    unittest.main()
