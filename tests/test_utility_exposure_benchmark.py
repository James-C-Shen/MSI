import unittest

from te_msi.evaluation.utility_exposure_benchmark import aggregate_policy_results, find_anomalies, pareto_frontier


def row(sample, policy, exposure, utility, identity=False):
    return {
        "status": "ok", "sample_id": sample, "policy_name": policy, "cloud_response": "answer",
        "identity_visible_to_cloud": identity,
        "fast_tie": {"total_exposure": exposure, "sensitivity_weighted_exposure": exposure,
                     "avoidable_exposure": exposure, "joint_exposure": 0.0, "metadata_exposure": 0.0,
                     "unit_exposures": []},
        "utility": {"task_score": utility, "local_utility_score": utility,
                    "formal_utility_score": None, "reference_semantic_similarity": 1.0,
                    "gpt_judge_score": None,
                    "diagnosis_match": {"top1_correct": utility == 1, "top3_correct": utility > 0,
                                        "gold_mentioned": utility > 0}},
        "metadata": {"utility_threshold": 0.8},
    }


class BenchmarkAggregationTests(unittest.TestCase):
    def test_pareto_dominance(self):
        points = [{"policy_name": "a", "x": 0.2, "y": 0.9}, {"policy_name": "b", "x": 0.5, "y": 0.8}]
        self.assertEqual(pareto_frontier(points, "x", "y"), {"a"})

    def test_aggregate_relative_metrics(self):
        rows = [row("s1", "all_retain", 0.8, 1.0), row("s1", "privacy_first", 0.4, 0.8)]
        summary = {item["policy_name"]: item for item in aggregate_policy_results(rows, "local_utility_score", 10, 3)}
        self.assertAlmostEqual(summary["privacy_first"]["exposure_reduction_vs_all_retain"], 0.5)
        self.assertAlmostEqual(summary["privacy_first"]["utility_retention_vs_all_retain"], 0.8)

    def test_anomaly_is_retained(self):
        rows = [row("s1", "all_retain", 0.5, 1.0), row("s1", "privacy_first", 0.7, 0.8, True)]
        kinds = {item["type"] for item in find_anomalies(rows, "local_utility_score")}
        self.assertIn("privacy_first_exceeds_all_retain", kinds)
        self.assertIn("protected_identity_leakage", kinds)


if __name__ == "__main__":
    unittest.main()
