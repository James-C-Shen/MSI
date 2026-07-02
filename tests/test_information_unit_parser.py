import unittest
import json
import subprocess
import sys
from json import JSONDecoder

from te_msi import Task
from te_msi import Action, build_default_runner
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.parser.task_semantic_parser import RuleBasedTaskSemanticParser


CHINESE_PROMPT = """张三昨天在北京协和医院确诊HIV
CD4=123，
请生成治疗建议。"""


class InformationUnitParserTests(unittest.TestCase):
    def _parse_json_documents(self, text: str):
        decoder = JSONDecoder()
        documents = []
        index = 0
        while index < len(text):
            while index < len(text) and text[index].isspace():
                index += 1
            if index >= len(text):
                break
            payload, index = decoder.raw_decode(text, index)
            documents.append(payload)
        return documents

    def test_chinese_medical_prompt_extracts_expected_information_units(self):
        task = Task("demo", "medical_recommendation", "生成治疗建议", utility_threshold=0.8)

        units = RuleInformationParser().parse(CHINESE_PROMPT, task)

        self.assertEqual(
            [(unit.uid, unit.category, unit.text) for unit in units],
            [
                ("I1", "姓名", "张三"),
                ("I2", "地点", "北京协和医院"),
                ("I3", "疾病", "HIV"),
                ("I4", "指标", "CD4=123"),
                ("I5", "任务", "生成治疗建议"),
            ],
        )

    def test_information_unit_exposes_sensitive_and_dependency_aliases(self):
        task = Task("demo", "medical_recommendation", "生成治疗建议", utility_threshold=0.8)
        units = RuleInformationParser().parse(CHINESE_PROMPT, task)
        enriched = RuleBasedTaskSemanticParser().enrich(units, task)
        by_category = {unit.category: unit for unit in enriched}

        self.assertGreater(by_category["姓名"].sensitive, by_category["任务"].sensitive)
        self.assertGreater(by_category["疾病"].dependency, by_category["地点"].dependency)

    def test_information_unit_json_contains_parser_schema_fields(self):
        task = Task("demo", "medical_recommendation", "生成治疗建议", utility_threshold=0.8)
        unit = RuleInformationParser().parse(CHINESE_PROMPT, task)[0]
        unit = RuleBasedTaskSemanticParser().enrich([unit], task)[0]

        self.assertEqual(
            unit.to_dict(),
            {
                "id": "I1",
                "raw_content": "张三",
                "span": [0, 2],
                "semantic_category": "姓名",
                "role": "identifier",
                "privacy_risk": 0.95,
                "task_dependency": 0.05,
                "source": [],
            },
        )

    def test_chinese_prompt_end_to_end_reaches_threshold_without_clouding_identity(self):
        task = Task("demo", "medical_recommendation", "生成治疗建议", utility_threshold=0.8)

        result = build_default_runner().run(CHINESE_PROMPT, task)

        self.assertGreaterEqual(result.utility_pred, task.utility_threshold)
        self.assertEqual(result.policy.actions["I1"], Action.LOCAL)
        self.assertNotIn("张三", result.cloud_observation.text)
        self.assertIn(result.policy.actions["I3"], {Action.ABSTRACT, Action.OBFUSCATE})
        self.assertIn(result.policy.actions["I4"], {Action.ABSTRACT, Action.OBFUSCATE})

    def test_parse_iu_script_outputs_units_for_prompt(self):
        completed = subprocess.run(
            [
                sys.executable,
                "scripts/parse_iu.py",
                "--parser",
                "rule",
                "--prompt",
                CHINESE_PROMPT,
                "--task-type",
                "medical_recommendation",
                "--instruction",
                "生成治疗建议",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)

        self.assertEqual(payload["task"]["task_type"], "medical_recommendation")
        self.assertEqual(payload["task"]["instruction"], "生成治疗建议")
        self.assertEqual(payload["information_units"][0]["id"], "I1")
        self.assertEqual(payload["information_units"][0]["raw_content"], "张三")
        self.assertEqual(payload["information_units"][0]["privacy_risk"], 0.0)
        self.assertEqual(payload["information_units"][0]["task_dependency"], 0.0)
        self.assertEqual(payload["information_units"][2]["semantic_category"], "疾病")
        self.assertIn("timing", payload)
        self.assertIn("parse_seconds", payload["timing"])

    def test_parse_iu_script_interactive_mode_reuses_parser_for_multiple_prompts(self):
        completed = subprocess.run(
            [
                sys.executable,
                "scripts/parse_iu.py",
                "--parser",
                "rule",
                "--interactive",
            ],
            input="张三昨天在北京协和医院确诊HIV，CD4=123，请生成治疗建议。\n王五今年30岁，月收入18000元，有房贷每月6000元，存款20万元，风险偏好中等，请给出理财规划建议。\nexit\n",
            check=True,
            capture_output=True,
            text=True,
        )
        documents = self._parse_json_documents(completed.stdout)
        self.assertEqual(len(documents), 2)
        first, second = documents

        self.assertEqual(first["task"]["task_type"], "medical_recommendation")
        self.assertEqual(first["information_units"][0]["raw_content"], "张三")
        self.assertEqual(second["task"]["task_type"], "financial_advice")
        self.assertEqual(second["information_units"][0]["raw_content"], "王五")
        self.assertIn("parse_seconds", first["timing"])

    def test_chinese_financial_prompt_extracts_structured_candidates(self):
        prompt = "王五今年30岁，月收入18000元，有房贷每月6000元，存款20万元，风险偏好中等，请给出理财规划建议。"
        task = Task("demo", "financial_advice", "给出理财规划建议", utility_threshold=0.8)

        units = RuleInformationParser().parse(prompt, task)

        self.assertEqual(
            [(unit.text, unit.category) for unit in units],
            [
                ("王五", "姓名"),
                ("30岁", "年龄"),
                ("月收入18000元", "收入"),
                ("房贷每月6000元", "负债"),
                ("存款20万元", "资产"),
                ("风险偏好中等", "风险偏好"),
                ("给出理财规划建议", "任务"),
            ],
        )

    def test_chinese_document_polishing_prompt_extracts_task_and_content(self):
        prompt = "请润色下面这段论文摘要，使其更加学术化：本文提出一种保护隐私的信息最小充分上传方法，可以减少敏感信息泄露。"
        task = Task("demo", "document_polishing", "润色下面这段论文摘要，使其更加学术化", utility_threshold=0.8)

        units = RuleInformationParser().parse(prompt, task)

        self.assertEqual(
            [(unit.text, unit.category) for unit in units],
            [
                ("润色下面这段论文摘要，使其更加学术化", "任务"),
                ("本文提出一种保护隐私的信息最小充分上传方法，可以减少敏感信息泄露。", "文本内容"),
            ],
        )

    def test_chinese_study_planning_prompt_extracts_task_goal(self):
        prompt = "张三计划申请美国硕士，需要准备托福、GRE、推荐信和个人陈述，请给出申请规划。"
        task = Task("demo", "study_planning", "给出申请规划", utility_threshold=0.8)

        units = RuleInformationParser().parse(prompt, task)

        self.assertIn(("给出申请规划", "任务"), [(unit.text, unit.category) for unit in units])

    def test_english_medical_diagnosis_prompt_extracts_structured_candidates(self):
        prompt = "A 51-year-old woman presents the symptoms of cough, pain, nasal congestion. What is the likely diagnosis?"
        task = Task("demo", "medical_diagnosis", "What is the likely diagnosis?", utility_threshold=0.8)

        units = RuleInformationParser().parse(prompt, task)

        self.assertEqual(
            [(unit.text, unit.category) for unit in units],
            [
                ("51-year-old", "age"),
                ("woman", "gender"),
                ("cough", "symptom"),
                ("pain", "symptom"),
                ("nasal congestion", "symptom"),
                ("What is the likely diagnosis?", "task_goal"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
