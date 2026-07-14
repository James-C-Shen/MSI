from te_msi.audit.recovery_calibration import closed_set_metrics


def test_calibration_metrics_include_topk_mrr_nll_brier_ece():
    metrics = closed_set_metrics([{"logits": [3.0, 0.0], "target_index": 0}, {"logits": [0.0, 3.0], "target_index": 1}])
    for key in ("top1_accuracy", "top5_accuracy", "mean_reciprocal_rank", "nll", "brier_score", "ece"):
        assert key in metrics
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
