"""Schemas and consistency checks for request emission manifests."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any


EMITTED_STATUSES = {
    "emitted", "emitted_via_equivalent_mention", "emitted_via_visible_parent",
    "merged_with_equivalent_unit",
}
VISIBLE_EXPLAINED_STATUSES = EMITTED_STATUSES | {
    "suppressed_by_parent", "suppressed_by_overlap_resolution", "omitted_empty_transform",
}


@dataclass
class RequestBuildResult:
    request_text: str
    emission_manifest: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)
    overlap_summary: dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        yield self.request_text
        yield self.emission_manifest

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_text": self.request_text,
            "emission_manifest": [dict(record) for record in self.emission_manifest],
            "warnings": list(self.warnings),
            "overlap_summary": dict(self.overlap_summary),
        }


def text_occurrence_count(text: str, value: Any) -> int:
    needle = str(value or "")
    if not needle:
        return 0
    if needle.isascii() and re.search(r"[A-Za-z0-9]", needle):
        return len(re.findall(rf"(?<!\w){re.escape(needle)}(?!\w)", text, re.IGNORECASE))
    return text.casefold().count(needle.casefold())


def validate_request_emission_consistency(
    allocation_policy: Any,
    cloud_request: str,
    emission_manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    allocation = allocation_policy.to_dict() if hasattr(allocation_policy, "to_dict") else allocation_policy
    units = allocation.get("allocated_units", allocation if isinstance(allocation, list) else [])
    records = {str(record.get("unit_id")): record for record in emission_manifest}
    hard_failures: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    counts = {
        "total_mentions": len(units), "emitted_mentions": 0, "local_hidden_mentions": 0,
        "merged_mentions": 0, "suppressed_mentions": 0,
        "unexplained_visible_omissions": 0, "unexplained_retain_omissions": 0,
        "invalid_span_omissions": 0, "unresolved_crossing_overlap_omissions": 0,
        "request_builder_errors": 0,
    }
    for unit in units:
        unit_id = str(unit.get("unit_id", unit.get("id", "")))
        action = str(getattr(unit.get("action", "local"), "value", unit.get("action", "local")))
        visible = bool(unit.get("visible_to_cloud")) and action != "local"
        record = records.get(unit_id)
        if record is None:
            hard_failures.append({"code": "missing_manifest_record", "unit_id": unit_id})
            counts["request_builder_errors"] += 1
            continue
        status = str(record.get("emission_status", ""))
        if status in EMITTED_STATUSES:
            counts["emitted_mentions"] += 1
        if status == "local_hidden":
            counts["local_hidden_mentions"] += 1
        if "merged" in status or "equivalent" in status:
            counts["merged_mentions"] += 1
        if status.startswith("suppressed"):
            counts["suppressed_mentions"] += 1
        if status == "omitted_invalid_span":
            counts["invalid_span_omissions"] += 1
        if status == "omitted_unresolved_crossing_overlap":
            counts["unresolved_crossing_overlap_omissions"] += 1
            hard_failures.append({"code": "unresolved_crossing_overlap", "unit_id": unit_id})
        if status == "omitted_request_builder_error":
            counts["request_builder_errors"] += 1
            hard_failures.append({"code": "request_builder_error", "unit_id": unit_id})

        if status.startswith("suppressed"):
            representative_id = str(record.get("suppressed_by_unit_id") or "")
            if not representative_id or representative_id not in records:
                counts["request_builder_errors"] += 1
                hard_failures.append({"code": "invalid_suppression_reference", "unit_id": unit_id})
        if "merged" in status or "equivalent" in status:
            representative_id = str(record.get("merged_into_unit_id") or "")
            if not representative_id or representative_id not in records:
                counts["request_builder_errors"] += 1
                hard_failures.append({"code": "invalid_merge_reference", "unit_id": unit_id})

        raw_found = text_occurrence_count(cloud_request, unit.get("raw_content")) > 0
        transformed_found = text_occurrence_count(cloud_request, unit.get("transformed_content")) > 0
        if action == "retain" and visible:
            explained = status in EMITTED_STATUSES and raw_found
            if not explained:
                counts["unexplained_retain_omissions"] += 1
                hard_failures.append({"code": "unexplained_retain_omission", "unit_id": unit_id, "status": status})
        elif action in {"abstract", "obfuscate"} and visible:
            empty_explained = status == "omitted_empty_transform" and not str(unit.get("transformed_content") or "")
            explained = (status in EMITTED_STATUSES and transformed_found) or status in {
                "merged_with_equivalent_unit", "emitted_via_equivalent_mention",
                "suppressed_by_parent", "suppressed_by_overlap_resolution",
            } or empty_explained
            if not explained:
                counts["unexplained_visible_omissions"] += 1
                hard_failures.append({"code": "unexplained_visible_omission", "unit_id": unit_id, "status": status})
        if status in EMITTED_STATUSES and record.get("request_span") is None:
            warnings.append({"code": "emitted_without_request_span", "unit_id": unit_id})
    return {
        "valid": not hard_failures,
        "hard_failures": hard_failures,
        "warnings": warnings,
        "summary": counts,
    }
