import json

import pytest

from te_msi.audit.type_wise_recovery import parse_type_wise_response


def test_type_wise_caps_sorts_and_fills_missing_types():
    raw = json.dumps({"results": [{"type": "name", "candidates": [{"value": "b", "confidence": 0.2}, {"value": "a", "confidence": 0.9}, {"value": "c", "confidence": 2}, {"value": "d", "confidence": 0.1}]}, {"type": "extra", "candidates": []}]})
    results, warnings = parse_type_wise_response(raw, ["name", "location"])
    assert [item["value"] for item in results[0]["candidates"]] == ["c", "a", "b"]
    assert results[1]["candidates"] == []
    assert "ignored_extra_type:extra" in warnings


def test_type_wise_rejects_invalid_schema():
    with pytest.raises(ValueError): parse_type_wise_response("{}", ["name"])

