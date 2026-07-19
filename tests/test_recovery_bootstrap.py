from te_msi.audit.bootstrap import bootstrap_ci, paired_bootstrap_difference


def test_cluster_bootstrap_is_reproducible_and_bounded():
    records = [{"sample_id": "s1", "dataset": "a", "correct": True}, {"sample_id": "s1", "dataset": "a", "correct": False}, {"sample_id": "s2", "dataset": "b", "correct": True}]
    metric = lambda rows: sum(item["correct"] for item in rows) / len(rows) if rows else 0
    first = bootstrap_ci(records, metric, n_bootstrap=100, seed=7, strata_key="dataset")
    second = bootstrap_ci(records, metric, n_bootstrap=100, seed=7, strata_key="dataset")
    assert first == second and 0 <= first["lower_95"] <= first["upper_95"] <= 1
    assert first["n_clusters"] == 2


def test_paired_bootstrap_uses_common_ids():
    metric = lambda rows: sum(item["value"] for item in rows) / len(rows) if rows else 0
    result = paired_bootstrap_difference([{"sample_id": "x", "value": 1}], [{"sample_id": "x", "value": 0}, {"sample_id": "y", "value": 1}], metric, n_bootstrap=20)
    assert result["n_pairs"] == 1 and result["estimate"] == 1

