import unittest

from te_msi.dependency.medical_context_rewriter import rewrite_medical_category_by_context


class MedicalHistoryContextRewriteTest(unittest.TestCase):
    def test_history_of_multiple_diseases(self):
        prompt = "A 60-year-old woman with a history of diabetes and hypertension presents with dizziness."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "diabetes", prompt, (38, 46)),
            "medical_history",
        )
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "hypertension", prompt, (51, 63)),
            "medical_history",
        )

    def test_with_chronic_condition(self):
        prompt = "A 60-year-old man with asthma presents with cough."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "asthma", prompt, (23, 29)),
            "medical_history",
        )

    def test_likely_diagnosis_is_not_history(self):
        prompt = "The likely diagnosis is pneumonia."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "pneumonia", prompt, (24, 33)),
            "diagnosis",
        )

    def test_new_diagnosis_is_not_history(self):
        prompt = "A new diagnosis of diabetes was made today."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "diabetes", prompt, (19, 27)),
            "diagnosis",
        )


if __name__ == "__main__":
    unittest.main()
