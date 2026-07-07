import unittest

from te_msi.parser.rule_parser import clean_medical_unit_text


class MedicalTextCleaningTest(unittest.TestCase):
    def test_lab_result_trailing_period_removed(self):
        self.assertEqual(clean_medical_unit_text("CRP 85.", "lab_result"), "CRP 85")
        self.assertEqual(clean_medical_unit_text("WBC 15.2", "lab_result"), "WBC 15.2")

    def test_vital_sign_trailing_period_removed(self):
        self.assertEqual(clean_medical_unit_text("blood pressure 180/100.", "vital_sign"), "blood pressure 180/100")

    def test_task_goal_keeps_question_mark(self):
        self.assertEqual(
            clean_medical_unit_text("What is the likely diagnosis?", "task_goal"),
            "What is the likely diagnosis?",
        )


if __name__ == "__main__":
    unittest.main()
