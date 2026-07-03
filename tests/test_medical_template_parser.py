import unittest

from te_msi import Task
from te_msi.parser.iu_pipeline import InformationUnitPipeline


class FailingSemanticParser:
    def preload(self):
        raise AssertionError("Llama should not be preloaded for medical templates")

    def parse(self, prompt, task, candidates):
        raise AssertionError("Llama should not be called for medical templates")


class FailingGLiNERExtractor:
    def preload(self):
        raise AssertionError("GLiNER should not be preloaded for medical templates")

    def parse(self, prompt, task):
        raise AssertionError("GLiNER should not be called for medical templates")


class MedicalTemplateParserTests(unittest.TestCase):
    def test_medical_template_simple(self):
        prompt = "A 22-year-old female presents the symptoms of pain, excessive tearing. What is the likely diagnosis?"
        pipeline = InformationUnitPipeline(
            gliner_extractor=FailingGLiNERExtractor(),
            semantic_parser=FailingSemanticParser(),
        )

        task, units = pipeline.parse_with_task(prompt, Task("iu_parse_demo", "general_qa", "answer the user request"))

        self.assertEqual(task.task_type, "medical_diagnosis")
        self.assertEqual(task.domain, "medical")
        self.assertEqual(task.instruction, "What is the likely diagnosis?")
        self.assertEqual(task.metadata["parser"], "medical_template")
        self.assertEqual(
            [(unit.raw_content, unit.semantic_category, unit.role) for unit in units],
            [
                ("22-year-old", "age", "reasoning_evidence"),
                ("female", "gender", "reasoning_evidence"),
                ("pain", "symptom", "reasoning_evidence"),
                ("excessive tearing", "symptom", "reasoning_evidence"),
                ("What is the likely diagnosis?", "task_goal", "task_goal"),
            ],
        )
        self.assertTrue(all(unit.privacy_risk == 0.0 for unit in units))
        self.assertTrue(all(unit.task_dependency == 0.0 for unit in units))

    def test_medical_template_complex_preserves_symptom_phrases(self):
        prompt = (
            "A 29-year-old female presents the symptoms of symptoms worse at night, nasal congestion, "
            "cough, fever, pain, cough with colored sputum, shortness of breath. What is the likely diagnosis?"
        )

        _, units = InformationUnitPipeline().parse_with_task(
            prompt,
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        self.assertEqual(
            [unit.raw_content for unit in units],
            [
                "29-year-old",
                "female",
                "symptoms worse at night",
                "nasal congestion",
                "cough",
                "fever",
                "pain",
                "cough with colored sputum",
                "shortness of breath",
                "What is the likely diagnosis?",
            ],
        )
        self.assertIn("cough with colored sputum", [unit.raw_content for unit in units])

    def test_no_gliner_no_llm_fallback_runs(self):
        prompt = "Alice has HbA1c=7.2 and needs advice."
        pipeline = InformationUnitPipeline(gliner_extractor=None, semantic_parser=None)

        task, units = pipeline.parse_with_task(prompt, Task("iu_parse_demo", "general_qa", "answer the user request"))

        self.assertEqual(task.task_id, "iu_parse_demo")
        self.assertTrue(units)

    def test_output_schema_contains_span_role_and_source(self):
        prompt = "A 22-year-old female presents the symptoms of pain. What is the likely diagnosis?"
        _, units = InformationUnitPipeline().parse_with_task(
            prompt,
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        payload = units[0].to_dict()

        self.assertEqual(
            set(payload),
            {"id", "raw_content", "span", "semantic_category", "role", "privacy_risk", "task_dependency", "source"},
        )
        self.assertEqual(payload["span"], [2, 13])
        self.assertEqual(payload["role"], "reasoning_evidence")
        self.assertEqual(payload["source"], ["medical_template"])

    def test_medical_roles_not_null(self):
        prompt = "A 51-year-old woman presents symptoms of cough, pain, nasal congestion. What is the likely diagnosis?"

        task, units = InformationUnitPipeline().parse_with_task(
            prompt,
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        categories = {unit.semantic_category for unit in units}
        self.assertEqual(task.task_type, "medical_diagnosis")
        self.assertEqual(task.domain, "medical")
        self.assertTrue({"age", "gender", "symptom", "task_goal"} <= categories)
        for unit in units:
            self.assertIsNotNone(unit.role)
            self.assertNotEqual(unit.role, "")
            self.assertEqual(unit.privacy_risk, 0.0)
            self.assertEqual(unit.task_dependency, 0.0)


if __name__ == "__main__":
    unittest.main()
