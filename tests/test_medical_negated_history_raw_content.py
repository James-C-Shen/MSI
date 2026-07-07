import unittest

from te_msi.dependency.medical_context_rewriter import (
    extract_negated_history_phrase,
    rewrite_medical_context_with_span,
)


def _span(prompt: str, text: str) -> tuple[int, int]:
    start = prompt.lower().index(text.lower())
    return start, start + len(text)


class MedicalNegatedHistoryRawContentTest(unittest.TestCase):
    def test_no_history_expands_raw_content(self):
        prompt = "A 65-year-old man with no history of pneumonia presents with cough."
        result = rewrite_medical_context_with_span("diagnosis", "pneumonia", prompt, _span(prompt, "pneumonia"))
        self.assertEqual(result.category, "negated_medical_history")
        self.assertEqual(result.raw_content, "no history of pneumonia")
        self.assertEqual(result.span, _span(prompt, "no history of pneumonia"))
        self.assertTrue(result.negated)

    def test_denies_history_expands_raw_content(self):
        prompt = "A 40-year-old woman denies history of asthma and presents with cough."
        result = rewrite_medical_context_with_span("diagnosis", "asthma", prompt, _span(prompt, "asthma"))
        self.assertEqual(result.raw_content, "denies history of asthma")
        self.assertEqual(result.category, "negated_medical_history")

    def test_without_prior_history_expands_raw_content(self):
        prompt = "A 50-year-old man without prior history of diabetes presents with chest pain."
        result = rewrite_medical_context_with_span("diagnosis", "diabetes", prompt, _span(prompt, "diabetes"))
        self.assertEqual(result.raw_content, "without prior history of diabetes")
        self.assertEqual(result.category, "negated_medical_history")

    def test_never_had_expands_raw_content(self):
        prompt = "A 50-year-old man has never had COPD and presents with shortness of breath."
        result = rewrite_medical_context_with_span("diagnosis", "COPD", prompt, _span(prompt, "COPD"))
        self.assertEqual(result.raw_content, "has never had COPD")
        self.assertEqual(result.category, "negated_medical_history")

    def test_positive_history_does_not_expand_as_negated(self):
        prompt = "A 65-year-old man with a history of pneumonia presents with cough."
        result = rewrite_medical_context_with_span("diagnosis", "pneumonia", prompt, _span(prompt, "pneumonia"))
        self.assertEqual(result.category, "medical_history")
        self.assertIsNone(result.raw_content)
        self.assertFalse(result.negated)

    def test_suspected_diagnosis_remains_diagnosis(self):
        prompt = "A 65-year-old man presents with cough and fever. Suspected pneumonia."
        result = rewrite_medical_context_with_span("diagnosis", "pneumonia", prompt, _span(prompt, "pneumonia"))
        self.assertEqual(result.category, "diagnosis")
        self.assertIsNone(result.raw_content)
        self.assertFalse(result.negated)

    def test_extract_phrase_ignores_prior_sentence(self):
        prompt = "No history of asthma. The likely diagnosis is pneumonia."
        self.assertIsNone(extract_negated_history_phrase("pneumonia", prompt, _span(prompt, "pneumonia")))


if __name__ == "__main__":
    unittest.main()
