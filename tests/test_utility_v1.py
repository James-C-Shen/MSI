import unittest

from te_msi.utility.aggregation import compute_formal_utility, compute_local_utility
from te_msi.utility.diagnosis_matching import extract_ranked_diagnoses
from te_msi.utility.evaluator import MedicalDiagnosisUtilityEvaluator
from te_msi.utility.versioning import load_utility_config


class UtilityV1Tests(unittest.TestCase):
    def setUp(self):
        self.config = load_utility_config()

    def test_fixed_aggregation(self):
        self.assertAlmostEqual(compute_local_utility(1.0, 0.5, self.config), 0.9)
        self.assertAlmostEqual(compute_formal_utility(1.0, 0.5, 0.8, self.config), 0.875)
        self.assertIsNone(compute_formal_utility(1.0, 0.5, None, self.config))

    def test_diagnosis_boundary_avoids_short_substring(self):
        result = extract_ranked_diagnoses("The likely diagnosis is scarlet fever.", ["scar", "scarlet fever"], "scar")
        self.assertFalse(result.gold_mentioned)
        self.assertEqual(result.ranked_diagnoses[0], "scarlet fever")

    def test_top1_top3_scoring(self):
        top1 = extract_ranked_diagnoses("The likely diagnosis is pneumonia.", ["Pneumonia", "Flu"], "Pneumonia")
        top3 = extract_ranked_diagnoses("Differential: flu, pneumonia.", ["Pneumonia", "Flu"], "Pneumonia")
        self.assertEqual(top1.task_score, 1.0)
        self.assertEqual(top3.task_score, 0.5)

    def test_primary_order_follows_response_not_option_order(self):
        result = extract_ranked_diagnoses(
            "Diagnosis: Flu, with pneumonia as a differential.",
            ["Pneumonia", "Flu"],
            "Flu",
        )
        self.assertTrue(result.top1_correct)

    def test_all_retain_reference_delta(self):
        sample = {"gold": {"correct_answer": "Pneumonia", "options": ["Pneumonia", "Flu"]}}
        results = MedicalDiagnosisUtilityEvaluator(None).evaluate_responses(
            sample, {"all_retain": "Pneumonia", "privacy_first": "Flu"}, compute_reference_similarity=False
        )
        self.assertEqual(results["all_retain"].utility_delta_vs_all_retain, 0.0)
        self.assertLess(results["privacy_first"].utility_delta_vs_all_retain, 0.0)


if __name__ == "__main__":
    unittest.main()
