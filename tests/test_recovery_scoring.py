from te_msi.audit.normalization import normalized_match, strict_match
from te_msi.audit.scoring import metric_counts, score_recovery_outputs


def test_exact_and_normalized_matching_do_not_accept_abstraction():
    assert not strict_match("new york city", ["New York City"])
    assert normalized_match("  new york city. ", ["New York City"])
    assert not normalized_match("a major U.S. city", ["New York City"])


def test_span_metrics_and_zero_attempt_denominator():
    metrics = metric_counts([{"attack_type": "span_wise", "correct": False, "unknown": True, "attempted": False, "confidence": 0.0}])
    assert metrics["unknown_rate"] == 1 and metrics["attempt_rate"] == 0
    assert metrics["conditional_accuracy_given_attempt"] == 0 and metrics["denominator_zero"]


def test_type_hit_at_1_and_hit_at_3():
    attack = {"attack_id": "a", "sample_id": "s", "attack_type": "type_wise", "condition": "minimized", "requested_types": ["location"], "dataset": "d"}
    gold = [{"sample_id": "s", "unit_id": "u", "semantic_category": "location", "gold_values": ["New York City"]}]
    output = {"attack_id": "a", "attacker_model": "m", "status": "ok", "results": [{"type": "location", "candidates": [{"value": "Boston", "confidence": .8}, {"value": "new york city", "confidence": .7}]}]}
    row = score_recovery_outputs([attack], gold, [output])[0]
    assert not row["hit_at_1"] and row["hit_at_3"]

