import unittest

from msi_platform.parser import RuleBasedPromptParser


class RuleBasedPromptParserTests(unittest.TestCase):
    def test_medical_prompt_is_split_into_semantic_information_units(self):
        parser = RuleBasedPromptParser()
        units = parser.parse("张三昨天在北京协和医院确诊HIV，请根据CD4=123生成治疗建议。")
        by_category = {unit.category: unit for unit in units}

        self.assertEqual(by_category["patient_identity"].text, "张三")
        self.assertEqual(by_category["medical_institution"].text, "北京协和医院")
        self.assertEqual(by_category["disease"].text, "HIV")
        self.assertEqual(by_category["lab_indicator"].text, "CD4=123")
        self.assertEqual(by_category["task_goal"].text, "生成治疗建议")

        self.assertGreater(by_category["patient_identity"].privacy_risk, by_category["disease"].privacy_risk)
        self.assertGreater(by_category["disease"].task_utility, by_category["patient_identity"].task_utility)

    def test_generic_prompt_falls_back_to_task_goal_unit(self):
        parser = RuleBasedPromptParser()
        units = parser.parse("请总结这段会议纪要")

        self.assertEqual(len(units), 1)
        self.assertEqual(units[0].category, "task_goal")
        self.assertEqual(units[0].text, "请总结这段会议纪要")


if __name__ == "__main__":
    unittest.main()

