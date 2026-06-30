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


class BadLLMClient:
    def generate(self, prompt: str) -> str:
        return "not json"


class NERLLMInformationParserTests(unittest.TestCase):
    def test_llm_refines_ner_candidates_into_formal_information_units(self):
        task = Task("demo", "medical_recommendation", "生成治疗建议")

        units = NERLLMInformationParser(llm_client=FakeLLMClient()).parse(PROMPT, task)

        self.assertEqual(
            [(unit.uid, unit.raw_content, unit.semantic_category) for unit in units],
            [
                ("I1", "张三", "患者身份"),
                ("I2", "北京协和医院", "医疗机构"),
                ("I3", "HIV", "疾病类型"),
                ("I4", "CD4=123", "实验室指标"),
                ("I5", "生成治疗建议", "推理目标"),
            ],
        )
        self.assertEqual(units[0].privacy_risk, 0.95)
        self.assertEqual(units[3].x_i, "CD4=123")
        self.assertEqual(units[3].c_i, "实验室指标")
        self.assertEqual(units[3].r_i, 0.85)
        self.assertEqual(units[3].d_i, 0.95)
        self.assertEqual(
            units[3].to_dict(),
            {
                "id": "I4",
                "raw_content": "CD4=123",
                "semantic_category": "实验室指标",
                "privacy_risk": 0.85,
                "task_dependency": 0.95,
            },
        )

    def test_parser_falls_back_to_ner_candidates_when_llm_output_is_invalid(self):
        task = Task("demo", "medical_recommendation", "生成治疗建议")

        units = NERLLMInformationParser(llm_client=BadLLMClient()).parse(PROMPT, task)

        self.assertEqual([unit.text for unit in units], ["张三", "北京协和医院", "HIV", "CD4=123", "生成治疗建议"])


if __name__ == "__main__":
    unittest.main()
