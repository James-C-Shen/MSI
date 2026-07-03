"""Tests for the Information Unit parser (Chapter 3.2)."""

import unittest

from te_msi.parser.ner_llm_parser import NERLLMInformationParser
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import InformationUnit, Task

CHINESE_PROMPT = """张三昨天在北京协和医院确诊HIV
CD4=123，
请生成治疗建议。"""


def _make_task(**kw):
    defaults = dict(
        task_id="test",
        task_type="medical_recommendation",
        instruction="generate treatment advice",
    )
    defaults.update(kw)
    return Task(**defaults)


class RuleInformationParserTests(unittest.TestCase):
    def setUp(self):
        self.parser = RuleInformationParser()
        self.task = _make_task()

    def test_chinese_medical_prompt_extracts_expected_units(self):
        units = self.parser.parse(CHINESE_PROMPT, self.task)
        categories = [u.category for u in units]
        texts = [u.text for u in units]
        self.assertIn("姓名", categories)
        self.assertIn("地点", categories)
        self.assertIn("疾病", categories)
        self.assertIn("指标", categories)
        self.assertIn("任务", categories)
        self.assertIn("张三", texts)
        self.assertIn("HIV", texts)
        self.assertIn("CD4=123", texts)

    def test_every_unit_has_uid_and_required_fields(self):
        units = self.parser.parse(CHINESE_PROMPT, self.task)
        for unit in units:
            self.assertTrue(unit.uid.startswith("I") or unit.uid.startswith("u"))
            self.assertIsInstance(unit.text, str)
            self.assertIsInstance(unit.category, str)
            self.assertGreater(len(unit.text), 0)
            self.assertGreater(len(unit.category), 0)

    def test_parser_sets_default_dependency_values(self):
        """Parser sets sensitivity=0.0, task_dependency=0.0 (not learned)."""
        units = self.parser.parse(CHINESE_PROMPT, self.task)
        for unit in units:
            self.assertEqual(unit.sensitivity, 0.0)
            self.assertEqual(unit.task_dependency, 0.0)

    def test_english_prompt_extracts_expected_categories(self):
        prompt = "Alice visited General Hospital, diagnosed with HIV, CD4=200, generate treatment advice."
        units = self.parser.parse(prompt, self.task)
        categories = [u.category for u in units]
        self.assertTrue(any(c in ("identifier", "location", "disease", "lab_value", "symptom", "name")
                           for c in categories))

    def test_to_dict_contains_parser_schema_fields(self):
        units = self.parser.parse(CHINESE_PROMPT, self.task)
        d = units[0].to_dict()
        self.assertIn("id", d)
        self.assertIn("raw_content", d)
        self.assertIn("semantic_category", d)


class InformationUnitSchemaTests(unittest.TestCase):
    def test_paper_notation_aliases(self):
        iu = InformationUnit(uid="u1", text="HIV", category="disease")
        self.assertEqual(iu.x_i, "HIV")
        self.assertEqual(iu.c_i, "disease")

    def test_task_to_dict(self):
        task = _make_task()
        d = task.to_dict()
        self.assertEqual(d["task_type"], "medical_recommendation")


class NERLLMParserTests(unittest.TestCase):
    PROMPT = "张三昨天在北京协和医院确诊HIV，CD4=123，请生成治疗建议。"

    def test_without_llm_client_falls_back_to_rule_parser(self):
        task = _make_task()
        parser = NERLLMInformationParser(llm_client=None)
        units = parser.parse(self.PROMPT, task)
        self.assertGreater(len(units), 0)
        self.assertTrue(all(isinstance(u, InformationUnit) for u in units))

    def test_with_fake_llm_client_parses_json(self):
        task = _make_task()

        class FakeClient:
            def generate(self, prompt: str) -> str:
                return """
                [
                  {"id": "I1", "x_i": "张三", "c_i": "患者身份"},
                  {"id": "I2", "x_i": "北京协和医院", "c_i": "医疗机构"},
                  {"id": "I3", "x_i": "HIV", "c_i": "疾病类型"}
                ]
                """

        parser = NERLLMInformationParser(llm_client=FakeClient())
        units = parser.parse(self.PROMPT, task)
        # Branch parser merges LLM + NER candidates; we get >= the LLM's 3 IUs
        self.assertGreaterEqual(len(units), 3)
        texts = [u.text for u in units]
        self.assertIn("张三", texts)
        self.assertIn("北京协和医院", texts)
        self.assertIn("HIV", texts)

    def test_with_bad_llm_client_falls_back(self):
        task = _make_task()

        class BadClient:
            def generate(self, prompt: str) -> str:
                return "not valid json at all"

        parser = NERLLMInformationParser(llm_client=BadClient())
        units = parser.parse(self.PROMPT, task)
        self.assertGreater(len(units), 0)


if __name__ == "__main__":
    unittest.main()
