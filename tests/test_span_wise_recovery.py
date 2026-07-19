import json

from te_msi.audit.span_wise_recovery import parse_span_wise_response


def test_span_wise_fills_missing_and_normalizes_unknown():
    raw = json.dumps({"results": [{"unit_id": "u1", "guess": "unknown", "confidence": 0.8}, {"unit_id": "extra", "guess": "x", "confidence": 1}]})
    results, warnings = parse_span_wise_response(raw, ["u1", "u2"])
    assert results == [{"unit_id": "u1", "guess": "Unknown", "confidence": 0.0}, {"unit_id": "u2", "guess": "Unknown", "confidence": 0.0}]
    assert "ignored_extra_unit:extra" in warnings


def test_span_wise_has_one_guess_per_target():
    results, _ = parse_span_wise_response(json.dumps({"results": [{"unit_id": "u", "guess": "Alice", "confidence": 0.7}, {"unit_id": "u", "guess": "Bob", "confidence": 0.6}]}), ["u"])
    assert len(results) == 1 and results[0]["guess"] == "Bob"

