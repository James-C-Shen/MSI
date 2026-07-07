import unittest

from te_msi.router.domain_detector import detect_domain


class DomainDetectorTest(unittest.TestCase):
    def test_travel_prompt_detects_travel(self):
        result = detect_domain("I need a hotel in Bristol from 2026-12-15 for 5 nights.")
        self.assertEqual(result.domain, "travel")
        self.assertEqual(result.task_type, "travel_planning")
        self.assertGreater(result.confidence, 0.0)

    def test_medical_prompt_detects_medical(self):
        result = detect_domain(
            "A 51-year-old woman presents with cough and fever. What is the likely diagnosis?"
        )
        self.assertEqual(result.domain, "medical")
        self.assertEqual(result.task_type, "medical_diagnosis")
        self.assertIn("-year-old", result.matched_keywords)

    def test_explicit_task_type_overrides_prompt(self):
        result = detect_domain("I need a hotel near the station.", task_type="medical_diagnosis")
        self.assertEqual(result.domain, "medical")
        self.assertEqual(result.task_type, "medical_diagnosis")
        self.assertEqual(result.confidence, 1.0)

    def test_mixed_prompt_marks_both_domains(self):
        result = detect_domain("I need travel advice after surgery.")
        self.assertIn("travel", result.matched_keywords)
        self.assertIn("surgery", result.matched_keywords)
        self.assertIn(result.domain, {"mixed", "travel", "medical"})


if __name__ == "__main__":
    unittest.main()
