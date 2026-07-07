from __future__ import annotations

import unittest

from te_msi.evaluation.dependency_metrics import (
    hard_slot_recall,
    identity_suppression_accuracy,
    ndcg_at_k,
    topk_recall,
)
from te_msi.schemas import InformationUnit


class DependencyMetricsTests(unittest.TestCase):
    def test_ndcg_perfect_ranking_is_one(self) -> None:
        self.assertAlmostEqual(ndcg_at_k([1.0, 0.7, 0.1], [0.9, 0.6, 0.2], k=3), 1.0)

    def test_topk_recall_finds_relevant_items(self) -> None:
        self.assertEqual(topk_recall([0.9, 0.8, 0.1], [0.7, 0.6, 0.2], k=2, threshold=0.7), 1.0)

    def test_identity_suppression_accuracy(self) -> None:
        units = [
            InformationUnit("I1", "Rachel", "person_name"),
            InformationUnit("I2", "07321", "phone"),
            InformationUnit("I3", "Belfast", "route_destination"),
        ]
        self.assertEqual(identity_suppression_accuracy(units, [0.04, 0.02, 0.8]), 1.0)

    def test_hard_slot_recall(self) -> None:
        units = [
            InformationUnit("I1", "Belfast", "route_destination"),
            InformationUnit("I2", "2026-07-25", "travel_date"),
            InformationUnit("I3", "Rachel", "person_name"),
        ]
        self.assertEqual(hard_slot_recall(units, [0.8, 0.7, 0.03]), 1.0)


if __name__ == "__main__":
    unittest.main()
