import unittest

from te_msi import Task
from te_msi.parser.ner_llm_parser import NERLLMInformationParser


PROMPT = "张三昨天在北京协和医院确诊HIV，CD4=123，请生成治疗建议。"


class FakeLLMClient:
    def generate(self, prompt: str) -> str:
        return """
        [
          {"x_i": "张三", "c_i": "患者身份", "r_i": 0.95, "d_i": 0.05, "u_i": {"local": 1.0, "abstract": 0.1, "obfuscate": 0.1, "cloud": 0.0}},
          {"x_i": "北京协和医院", "c_i": "医疗机构", "r_i": 0.75, "d_i": 0.35, "u_i": {"local": 0.1, "abstract": 0.7, "obfuscate": 0.5, "cloud": 0.8}},
          {"x_i": "HIV", "c_i": "疾病类型", "r_i": 0.95, "d_i": 0.95, "u_i": {"local": 0.0, "abstract": 0.4, "obfuscate": 0.85, "cloud": 1.0}},
          {"x_i": "CD4=123", "c_i": "实验室指标", "r_i": 0.85, "d_i": 0.95, "u_i": {"local": 0.0, "abstract": 0.75, "obfuscate": 0.9, "cloud": 1.0}},
          {"x_i": "生成治疗建议", "c_i": "推理目标", "r_i": 0.10, "d_i": 0.95, "u_i": {"local": 0.0, "abstract": 1.0, "obfuscate": 0.8, "cloud": 1.0}}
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
        self.assertEqual(units[2].processing_utility["obfuscate"], 0.85)
        self.assertEqual(units[3].x_i, "CD4=123")
        self.assertEqual(units[3].c_i, "实验室指标")
        self.assertEqual(units[3].r_i, 0.85)
        self.assertEqual(units[3].d_i, 0.95)
        self.assertEqual(units[3].u_i["cloud"], 1.0)

    def test_parser_falls_back_to_ner_candidates_when_llm_output_is_invalid(self):
        task = Task("demo", "medical_recommendation", "生成治疗建议")

        units = NERLLMInformationParser(llm_client=BadLLMClient()).parse(PROMPT, task)

        self.assertEqual([unit.text for unit in units], ["张三", "北京协和医院", "HIV", "CD4=123", "生成治疗建议"])


if __name__ == "__main__":
    unittest.main()

