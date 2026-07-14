import unittest

from te_msi import Task
from te_msi.parser.ner_llm_parser import NERLLMInformationParser


PROMPT = "张三昨天在北京协和医院确诊HIV，CD4=123，请生成治疗建议。"


class FakeLLMClient:
    def generate(self, prompt: str) -> str:
        return """
        [
          {"id": "I1", "x_i": "张三", "c_i": "患者身份", "r_i": 0.95, "d_i": 0.05},
          {"id": "I2", "x_i": "北京协和医院", "c_i": "医疗机构", "r_i": 0.75, "d_i": 0.35},
          {"id": "I3", "x_i": "HIV", "c_i": "疾病类型", "r_i": 0.95, "d_i": 0.95},
          {"id": "I4", "x_i": "CD4=123", "c_i": "实验室指标", "r_i": 0.85, "d_i": 0.95},
          {"id": "I5", "x_i": "生成治疗建议", "c_i": "推理目标", "r_i": 0.10, "d_i": 0.95}
        ]
        """


class FakeStructuredLLMClient:
    def generate(self, prompt: str) -> str:
        return """
        {
          "task": {
            "task_type": "travel_planning",
            "instruction": "给出旅游规划意见"
          },
          "information_units": [
            {"id": "I1", "raw_content": "张三", "semantic_category": "姓名", "privacy_risk": 0.9, "task_dependency": 0.1},
            {"id": "I2", "raw_content": "7月1日至7月20日", "semantic_category": "时间", "privacy_risk": 0.3, "task_dependency": 0.8},
            {"id": "I3", "raw_content": "日本", "semantic_category": "地点", "privacy_risk": 0.4, "task_dependency": 0.9},
            {"id": "I4", "raw_content": "旅游规划意见", "semantic_category": "任务", "privacy_risk": 0.1, "task_dependency": 1.0}
          ]
        }
        """


class BadLLMClient:
    def generate(self, prompt: str) -> str:
        return "not json"


class PartialMedicalLLMClient:
    def generate(self, prompt: str) -> str:
        return """
        {
          "task": {
            "task_type": "medical_recommendation",
            "instruction": "answer the user request"
          },
          "information_units": [
            {"id": "I1", "raw_content": "上海瑞金医院", "semantic_category": "地点", "privacy_risk": 0.0, "task_dependency": 0.0},
            {"id": "I2", "raw_content": "糖尿病", "semantic_category": "疾病", "privacy_risk": 0.0, "task_dependency": 0.0}
          ]
        }
        """


class NERLLMInformationParserTests(unittest.TestCase):
    def test_llm_prompt_includes_few_shot_examples_by_default(self):
        parser = NERLLMInformationParser(llm_client=FakeStructuredLLMClient())
        task = Task("demo", "study_planning", "给出申请规划")

        prompt = parser._build_llm_prompt(
            "张三计划申请美国硕士，需要准备托福、GRE、推荐信和个人陈述，请给出申请规划。",
            task,
            [],
        )

        self.assertIn("Few-shot examples", prompt)
        self.assertIn("study_planning", prompt)
        self.assertIn("给出申请规划", prompt)

    def test_llm_prompt_can_disable_few_shot_examples(self):
        parser = NERLLMInformationParser(llm_client=FakeStructuredLLMClient(), use_few_shot=False)
        task = Task("demo", "study_planning", "给出申请规划")

        prompt = parser._build_llm_prompt(
            "张三计划申请美国硕士，需要准备托福、GRE、推荐信和个人陈述，请给出申请规划。",
            task,
            [],
        )

        self.assertNotIn("Few-shot examples", prompt)

    def test_llm_identifies_task_category_and_information_units_together(self):
        seed_task = Task("demo", "general_qa", "answer the user request")

        task, units = NERLLMInformationParser(llm_client=FakeStructuredLLMClient()).parse_with_task(
            "张三将在7月1日至7月20日去日本旅游，给出旅游规划意见。",
            seed_task,
        )

        self.assertEqual(task.task_id, "demo")
        self.assertEqual(task.task_type, "travel_planning")
        self.assertEqual(task.instruction, "给出旅游规划意见")
        self.assertEqual(
            [(unit.uid, unit.raw_content, unit.semantic_category) for unit in units],
            [
                ("I1", "张三", "unknown"),
                ("I2", "7月1日至7月20日", "unknown"),
                ("I3", "日本", "unknown"),
                ("I4", "给出旅游规划意见", "unknown"),
            ],
        )
        self.assertTrue(all(unit.privacy_risk == 0.0 for unit in units))
        self.assertTrue(all(unit.task_dependency == 0.0 for unit in units))
        self.assertEqual(
            [unit.metadata["original_semantic_category"] for unit in units],
            ["姓名", "时间", "地点", "任务"],
        )

    def test_llm_is_skipped_when_fast_candidates_are_sufficient(self):
        task = Task("demo", "medical_recommendation", "生成治疗建议")

        units = NERLLMInformationParser(llm_client=FakeLLMClient()).parse(PROMPT, task)

        self.assertEqual(
            [(unit.uid, unit.raw_content, unit.semantic_category) for unit in units],
            [
                ("I1", "张三", "unknown"),
                ("I2", "北京协和医院", "unknown"),
                ("I3", "HIV", "unknown"),
                ("I4", "CD4=123", "unknown"),
                ("I5", "生成治疗建议", "unknown"),
            ],
        )
        self.assertEqual(units[0].privacy_risk, 0.0)
        self.assertEqual(units[3].x_i, "CD4=123")
        self.assertEqual(units[3].c_i, "unknown")
        self.assertEqual(units[3].metadata["original_semantic_category"], "指标")
        self.assertEqual(units[3].r_i, 0.0)
        self.assertEqual(units[3].d_i, 0.0)
        self.assertEqual(
            units[3].to_dict(),
            {
                "id": "I4",
                "raw_content": "CD4=123",
                "span": [17, 24],
                "semantic_category": "unknown",
                "role": "reasoning_evidence",
                "privacy_risk": 0.0,
                "task_dependency": 0.0,
                "source": ["regex"],
            },
        )

    def test_parser_falls_back_to_ner_candidates_when_llm_output_is_invalid(self):
        task = Task("demo", "medical_recommendation", "生成治疗建议")

        units = NERLLMInformationParser(llm_client=BadLLMClient()).parse(PROMPT, task)

        self.assertEqual([unit.text for unit in units], ["张三", "北京协和医院", "HIV", "CD4=123", "生成治疗建议"])

    def test_llm_partial_output_is_completed_with_ner_candidates(self):
        prompt = "李四今年45岁，最近空腹血糖8.9，在上海瑞金医院被诊断为2型糖尿病，请给出用药和饮食建议。"
        seed_task = Task("demo", "general_qa", "answer the user request")

        task, units = NERLLMInformationParser(llm_client=PartialMedicalLLMClient()).parse_with_task(prompt, seed_task)

        self.assertEqual(task.task_type, "medical_recommendation")
        self.assertEqual(task.instruction, "给出用药和饮食建议")
        self.assertEqual(
            [(unit.raw_content, unit.semantic_category) for unit in units],
            [
                ("李四", "unknown"),
                ("45岁", "unknown"),
                ("空腹血糖8.9", "unknown"),
                ("上海瑞金医院", "unknown"),
                ("2型糖尿病", "unknown"),
                ("给出用药和饮食建议", "unknown"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
