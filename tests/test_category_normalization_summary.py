from __future__ import annotations

import pytest

from te_msi.categories import NORMALIZER_VERSION, normalize_information_units, summarize_category_normalization


def test_category_normalization_summary_is_complete_and_bounded() -> None:
    units = [
        {"id": "I1", "raw_content": "HIV", "semantic_category": "Disease"},
        {"id": "I2", "raw_content": "asthma", "semantic_category": "diagnosis"},
        {"id": "I3", "raw_content": "WBC=15.2", "semantic_category": "Lab Result"},
        {"id": "I4", "raw_content": "x" * 300, "semantic_category": "unknown_x"},
    ]
    with pytest.warns(RuntimeWarning):
        normalized = normalize_information_units(units)

    summary = summarize_category_normalization(
        normalized,
        max_unknown_examples=1,
        excerpt_length=80,
    )

    assert summary["normalizer_version"] == NORMALIZER_VERSION
    assert summary["total_units"] == 4
    assert summary["canonical_count"] == 3
    assert summary["alias_applied_count"] == 1
    assert summary["unknown_count"] == 1
    assert summary["unknown_rate"] == 0.25
    assert summary["original_category_counts"]["Disease"] == 1
    assert summary["normalized_token_counts"]["lab_result"] == 1
    assert summary["canonical_category_counts"] == {
        "diagnosis": 2,
        "lab_result": 1,
        "unknown": 1,
    }
    assert len(summary["unknown_examples"]) == 1
    assert summary["unknown_examples"][0]["unit_id"] == "I4"
    assert len(summary["unknown_examples"][0]["raw_content_excerpt"]) == 80


def test_copy_true_does_not_share_metadata_with_source() -> None:
    source = {
        "id": "I1",
        "raw_content": "HIV",
        "semantic_category": "Disease",
        "metadata": {"parser": {"source": "fixture"}},
    }
    normalized = normalize_information_units([source], copy_units=True)
    normalized[0]["metadata"]["parser"]["source"] = "changed"

    assert source["semantic_category"] == "Disease"
    assert source["metadata"]["parser"]["source"] == "fixture"


def test_summary_validates_limits() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        summarize_category_normalization([], max_unknown_examples=-1)
    with pytest.raises(ValueError, match="positive"):
        summarize_category_normalization([], excerpt_length=0)
