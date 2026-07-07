import unittest

from te_msi.dependency.medical_context_rewriter import (
    detect_negated_medical_history_context,
    rewrite_medical_category_by_context,
)


def _span(prompt: str, text: str) -> tuple[int, int]:
    start = prompt.lower().index(text.lower())
    return start, start + len(text)


class MedicalNegatedHistoryContextTest(unittest.TestCase):
    def test_no_history_rewrites_to_negated_history(self):
        prompt = "A 65-year-old man with no history of pneumonia presents with cough and fever."
        span = _span(prompt, "pneumonia")
        self.assertTrue(detect_negated_medical_history_context("pneumonia", prompt, span))
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "pneumonia", prompt, span),
            "negated_medical_history",
        )

    def test_positive_history_still_rewrites_to_medical_history(self):
        prompt = "A 65-year-old man with a history of pneumonia presents with cough and fever."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "pneumonia", prompt, _span(prompt, "pneumonia")),
            "medical_history",
        )

    def test_suspected_diagnosis_is_not_negated_history(self):
        prompt = "A 65-year-old man presents with cough and fever. Suspected pneumonia."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "pneumonia", prompt, _span(prompt, "pneumonia")),
            "diagnosis",
        )

    def test_likely_diagnosis_is_not_negated_history(self):
        prompt = "The likely diagnosis is pneumonia."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "pneumonia", prompt, _span(prompt, "pneumonia")),
            "diagnosis",
        )

    def test_denies_history(self):
        prompt = "A 40-year-old woman denies history of asthma and presents with cough."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "asthma", prompt, _span(prompt, "asthma")),
            "negated_medical_history",
        )

    def test_without_prior_history(self):
        prompt = "A 50-year-old man without prior history of diabetes presents with chest pain."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "diabetes", prompt, _span(prompt, "diabetes")),
            "negated_medical_history",
        )

    def test_never_had(self):
        prompt = "A 50-year-old man has never had COPD and presents with shortness of breath."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "COPD", prompt, _span(prompt, "COPD")),
            "negated_medical_history",
        )

    def test_pmh_negative_for(self):
        prompt = "PMH negative for hypertension. The patient presents with dizziness."
        self.assertEqual(
            rewrite_medical_category_by_context("diagnosis", "hypertension", prompt, _span(prompt, "hypertension")),
            "negated_medical_history",
        )


if __name__ == "__main__":
    unittest.main()
