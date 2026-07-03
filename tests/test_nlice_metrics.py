import unittest

from te_msi.training.nlice_metrics import compute_nlice_ranking_metrics


class NLICEMetricsTests(unittest.TestCase):
    def test_compute_seed_and_group_ranking_metrics(self):
        record = {
            "information_units": [
                {"raw_content": "51-year-old", "semantic_category": "age"},
                {"raw_content": "cough", "semantic_category": "symptom"},
                {"raw_content": "pain", "semantic_category": "symptom"},
                {"raw_content": "nasal congestion", "semantic_category": "symptom"},
            ],
            "metadata": {
                "seed_evidence": "pain",
                "symptoms_mask": ["pain"],
                "symptoms_remain": ["cough", "nasal congestion"],
            },
        }
        scores = [0.05, 0.30, 0.90, 0.20]

        metrics = compute_nlice_ranking_metrics(record, scores)

        self.assertEqual(metrics["seed_rank"], 1)
        self.assertEqual(metrics["seed_top1"], 1.0)
        self.assertAlmostEqual(metrics["masked_mean_score"], 0.90)
        self.assertAlmostEqual(metrics["remain_mean_score"], 0.25)
        self.assertEqual(metrics["masked_above_remain_rate"], 1.0)

    def test_missing_groups_return_zero_metrics(self):
        record = {
            "information_units": [{"raw_content": "cough", "semantic_category": "symptom"}],
            "metadata": {"seed_evidence": "", "symptoms_mask": [], "symptoms_remain": []},
        }

        metrics = compute_nlice_ranking_metrics(record, [0.2])

        self.assertEqual(metrics["seed_top1"], 0.0)
        self.assertEqual(metrics["seed_rank"], 0)
        self.assertEqual(metrics["masked_above_remain_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
