from collections import defaultdict

import pytest

from te_msi.exposure.recoverability_gbt_dataset import normalized_sample_weights


def test_sample_weights_balance_samples_across_policy_and_target_counts():
    rows = [
        {"sample_id": "a", "policy_name": "p1"},
        {"sample_id": "a", "policy_name": "p1"},
        {"sample_id": "a", "policy_name": "p2"},
        {"sample_id": "b", "policy_name": "p1"},
    ]
    weights = normalized_sample_weights(rows)
    totals = defaultdict(float)
    for row, weight in zip(rows, weights):
        totals[row["sample_id"]] += weight
    assert totals["a"] == pytest.approx(totals["b"])
    assert sum(weights) / len(weights) == pytest.approx(1.0)
