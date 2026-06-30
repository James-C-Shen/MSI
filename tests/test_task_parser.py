import unittest

from te_msi.parser.task_parser import RuleBasedTaskParser


class RuleBasedTaskParserTests(unittest.TestCase):
    def test_infers_medical_recommendation_task_from_prompt(self):
        prompt = "张三昨天在北京协和医院确诊HIV，CD4=123，请生成治疗建议。"

        task = RuleBasedTaskParser().parse(prompt)

        self.assertEqual(task.task_type, "medical_recommendation")
        self.assertEqual(task.instruction, "生成治疗建议")

    def test_explicit_task_overrides_inferred_task(self):
        prompt = "请总结这段会议纪要。"

        task = RuleBasedTaskParser().parse(
            prompt,
            task_type="document_polishing",
            instruction="润色文本",
        )

        self.assertEqual(task.task_type, "document_polishing")
        self.assertEqual(task.instruction, "润色文本")

    def test_infers_document_polishing_instruction_before_colon(self):
        prompt = "请润色下面这段论文摘要，使其更加学术化：本文提出一种保护隐私的信息最小充分上传方法，可以减少敏感信息泄露。"

        task = RuleBasedTaskParser().parse(prompt)

        self.assertEqual(task.task_type, "document_polishing")
        self.assertEqual(task.instruction, "润色下面这段论文摘要，使其更加学术化")


if __name__ == "__main__":
    unittest.main()

