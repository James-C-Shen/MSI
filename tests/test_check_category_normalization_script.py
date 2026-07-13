from __future__ import annotations

import json

import pytest

from scripts.check_category_normalization import audit_payloads, main


def test_audit_payloads_handles_nested_search_and_does_not_mutate_input() -> None:
    payload = {
        "sample_id": "s1",
        "task": {"domain": "medical", "task_type": "medical_advice"},
        "search": {
            "candidate": {
                "allocation_policy": {
                    "allocated_units": [
                        {"unit_id": "I1", "raw_content": "HIV", "semantic_category": "Disease"}
                    ]
                }
            }
        },
    }

    report, normalized = audit_payloads([payload])

    assert report["normalizer_version"] == "category_normalizer_v1"
    assert report["alias_applied_count"] == 1
    assert payload["search"]["candidate"]["allocation_policy"]["allocated_units"][0]["semantic_category"] == "Disease"
    assert normalized[0]["search"]["candidate"]["allocation_policy"]["allocated_units"][0]["semantic_category"] == "diagnosis"


def test_audit_payloads_rejects_unrecognized_structure() -> None:
    with pytest.raises(ValueError, match="No recognizable Information Units"):
        audit_payloads([{"sample_id": "empty"}])


def test_cli_writes_report_only_unless_normalized_path_is_explicit(tmp_path, monkeypatch) -> None:
    input_path = tmp_path / "input.json"
    report_path = tmp_path / "report.json"
    normalized_path = tmp_path / "normalized.json"
    input_path.write_text(
        json.dumps({"units": [{"id": "I1", "raw_content": "opaque", "semantic_category": "new_x"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "check_category_normalization.py",
            "--input",
            str(input_path),
            "--out",
            str(report_path),
            "--max-unknown-rate",
            "0.0",
        ],
    )

    assert main() == 0
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "warn"
    assert not normalized_path.exists()

    monkeypatch.setattr(
        "sys.argv",
        [
            "check_category_normalization.py",
            "--input",
            str(input_path),
            "--out",
            str(report_path),
            "--strict",
            "--write-normalized",
            str(normalized_path),
        ],
    )
    assert main() == 1
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "fail"
    assert json.loads(normalized_path.read_text(encoding="utf-8"))["units"][0]["semantic_category"] == "unknown"
