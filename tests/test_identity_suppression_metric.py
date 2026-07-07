import unittest

from te_msi.evaluation.dependency_metrics import identity_suppression_accuracy


class IdentitySuppressionMetricTest(unittest.TestCase):
    def test_all_identity_scores_suppressed(self):
        units = [
            {"semantic_category": "person_name"},
            {"semantic_category": "phone"},
            {"semantic_category": "symptom"},
        ]
        self.assertEqual(identity_suppression_accuracy(units, [0.03, 0.04, 0.8]), 1.0)

    def test_partial_identity_suppression(self):
        units = [
            {"semantic_category": "person_name"},
            {"semantic_category": "phone"},
            {"semantic_category": "symptom"},
        ]
        self.assertEqual(identity_suppression_accuracy(units, [0.20, 0.04, 0.8]), 0.5)

    def test_no_identity_returns_none(self):
        units = [{"semantic_category": "symptom"}, {"semantic_category": "age"}]
        self.assertIsNone(identity_suppression_accuracy(units, [0.8, 0.4]))


if __name__ == "__main__":
    unittest.main()
