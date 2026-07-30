"""Aggregate acceptance checks for Boundary-Consistent IU Pipeline v1."""

from __future__ import annotations

import hashlib
from typing import Any

from te_msi.pipeline.request_emission import validate_request_emission_consistency


HARD_LOCAL_CLASSES = {
    "unknown", "reconstruction_error", "instruction_contains_raw",
    "visible_parent_contains_local_child", "placeholder_lexical_collision",
    "unresolved_overlap_leak",
}


def check_boundary_consistent_pipeline(rows: list[dict[str, Any]], parser_audit: dict[str, Any] | None = None) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    counters = {
        "policy_rows": len(rows), "mention_count": 0, "entity_count": 0,
        "unexplained_disclose_omissions": 0, "unexplained_visible_omissions": 0,
        "request_builder_errors": 0, "unresolved_crossing_overlap": 0,
        "unclassified_local_exposure": 0, "duplicate_entity_visible_elsewhere": 0,
        "builder_induced_local_exposure": 0, "placeholder_lexical_collision": 0,
        "unknown_actions": 0, "non_leaking_local_not_zero": 0,
        "generic_category_value_collision": 0,
        "answer_option_visible_elsewhere": 0,
    }
    for row in rows:
        allocation = row.get("allocation_policy", {})
        units = allocation.get("allocated_units", [])
        request = str(row.get("minimal_cloud_request", ""))
        manifest = row.get("request_emission_manifest", [])
        # Recompute from canonical row data so stricter validators are not
        # bypassed by a stale report embedded by an older benchmark run.
        consistency = validate_request_emission_consistency(allocation, request, manifest)
        for key in ("unexplained_disclose_omissions", "unexplained_visible_omissions", "request_builder_errors"):
            counters[key] += int(consistency.get("summary", {}).get(key, 0))
        counters["unresolved_crossing_overlap"] += int(consistency.get("summary", {}).get("unresolved_crossing_overlap_omissions", 0))
        for failure in consistency.get("hard_failures", []):
            failures.append({"sample_id": row.get("sample_id"), "policy": row.get("policy_name"), **failure})

        fast = row.get("fast_tie", {})
        mention_exposures = fast.get("unit_exposures", [])
        entity_exposures = fast.get("entity_exposures", [])
        counters["mention_count"] += len(mention_exposures)
        counters["entity_count"] += len(entity_exposures)
        by_entity: dict[str, list[float]] = {}
        mention_by_id: dict[str, dict[str, Any]] = {}
        for mention in mention_exposures:
            mention_by_id[str(mention.get("unit_id"))] = mention
            if not mention.get("mention_id") or not mention.get("entity_group_id"):
                failures.append({"code": "missing_mention_or_entity_id", "unit_id": mention.get("unit_id")})
            if str(mention.get("action", "")).casefold() not in {"disclose", "abstract", "obfuscate", "local"}:
                counters["unknown_actions"] += 1
                failures.append({"code": "unknown_action", "unit_id": mention.get("unit_id"), "action": mention.get("action")})
            value = float(mention.get("direct_visibility", -1.0))
            if not 0.0 <= value <= 1.0:
                failures.append({"code": "mention_direct_out_of_range", "unit_id": mention.get("unit_id")})
            by_entity.setdefault(str(mention.get("entity_group_id")), []).append(value)
            metadata = mention.get("metadata", {}).get("direct_visibility", {})
            if metadata.get("request_boundary_checked") is not True:
                failures.append({"code": "request_boundary_not_checked", "unit_id": mention.get("unit_id")})
            if metadata.get("raw_value_found_in_cloud_request") and value != 1.0:
                failures.append({"code": "raw_in_request_not_full_direct", "unit_id": mention.get("unit_id")})
            if metadata.get("visibility_conflict"):
                failures.append({"code": "visibility_conflict", "unit_id": mention.get("unit_id")})
        entity_direct_by_id: dict[str, float] = {}
        for entity in entity_exposures:
            group_id = str(entity.get("entity_group_id"))
            value = float(entity.get("entity_direct_visibility", -1.0))
            entity_direct_by_id[group_id] = value
            expected = max(by_entity.get(group_id, [-1.0]))
            if not 0.0 <= value <= 1.0 or value != expected:
                failures.append({"code": "invalid_entity_direct_max", "entity_group_id": group_id, "actual": value, "expected": expected})
            expected_prefix = f"E_{entity.get('semantic_category', 'unknown')}_"
            if not group_id.startswith(expected_prefix) or len(group_id.rsplit("_", 1)[-1]) != 12:
                failures.append({"code": "unstable_entity_group_id", "entity_group_id": group_id})

        if row.get("policy_name") == "all_disclose" and any(float(item.get("direct_visibility", 0.0)) != 1.0 for item in mention_exposures):
            failures.append({"code": "all_disclose_direct_not_one", "sample_id": row.get("sample_id")})
        for cause in row.get("local_exposure_causes", []):
            leak_class = str(cause.get("leak_class", "unknown"))
            mention = mention_by_id.get(str(cause.get("unit_id")), {})
            if leak_class == "no_leak" and float(mention.get("direct_visibility", -1.0)) != 0.0:
                counters["non_leaking_local_not_zero"] += 1
                failures.append({"code": "non_leaking_local_direct_not_zero", "unit_id": cause.get("unit_id")})
            if leak_class in {"duplicate_entity_visible_elsewhere", "answer_option_visible_elsewhere"}:
                counters[leak_class] += 1
                if not cause.get("entity_group_id") or not cause.get("explaining_unit_ids"):
                    failures.append({"code": "unexplained_duplicate_entity_local_exposure", "unit_id": cause.get("unit_id")})
                elif entity_direct_by_id.get(str(cause.get("entity_group_id"))) != 1.0:
                    failures.append({"code": "duplicate_entity_direct_not_one", "unit_id": cause.get("unit_id")})
            if leak_class == "unknown":
                counters["unclassified_local_exposure"] += 1
            if leak_class == "reconstruction_error":
                counters["builder_induced_local_exposure"] += 1
            if leak_class == "placeholder_lexical_collision":
                counters["placeholder_lexical_collision"] += 1
            if leak_class == "generic_category_value_collision":
                counters["generic_category_value_collision"] += 1
            if leak_class in HARD_LOCAL_CLASSES:
                failures.append({"code": f"hard_local_exposure:{leak_class}", "unit_id": cause.get("unit_id")})

    if parser_audit is not None:
        parser_audit = parser_audit.get("overall", parser_audit)
        required = {"span", "category", "joint", "per_category", "confusion_matrix", "privacy_weighted_recall"}
        missing = sorted(required - set(parser_audit))
        if missing:
            failures.append({"code": "parser_metrics_v2_missing", "fields": missing})
    elif rows:
        warnings.append({"code": "parser_audit_not_provided"})
    status = "FAIL" if failures else ("WARN" if warnings else "PASS")
    return {
        "status": status,
        "valid": not failures,
        "hard_failure_count": len(failures),
        "hard_failures": failures[:200],
        "warning_count": len(warnings),
        "warnings": warnings,
        "summary": counters,
        "entity_id_protocol_hash": hashlib.sha256(b"sha256(category\\0normalized_raw), prefix 12").hexdigest(),
    }
