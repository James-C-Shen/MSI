"""Boundary adapters for delegation baselines whose cloud prompt is generated externally.

PAPILLON emits a free-form cloud request rather than an MSI action map.  These
helpers derive a conservative, auditable action map from the *actual* request:
an upstream PII item is DISCLOSE only when its raw value is present at the cloud
boundary; otherwise it is LOCAL.  Fast-TIE still consumes the full request, so
recoverability and metadata exposure remain request-aware.
"""

from __future__ import annotations

import hashlib
from typing import Any

from te_msi.allocation.transforms import transform_information_unit
from te_msi.categories import normalize_information_units


def _contains(text: str, value: str) -> bool:
    return bool(value and value.casefold() in text.casefold())


def delegation_policy_from_request(
    information_units: list[dict[str, Any]],
    cloud_request: str,
    *,
    name: str,
) -> dict[str, Any]:
    """Create a conservative action map for a free-form delegation request."""
    allocated_units: list[dict[str, Any]] = []
    for unit in normalize_information_units(information_units, copy_units=True):
        unit_id = str(unit.get("id", unit.get("uid", "")))
        raw = str(unit.get("raw_content", unit.get("text", "")) or "")
        visible = _contains(cloud_request, raw)
        action = "disclose" if visible else "local"
        transform = transform_information_unit(unit, action)
        allocated_units.append({
            "unit_id": unit_id,
            "mention_id": str(unit.get("mention_id") or unit_id),
            "entity_group_id": str(unit.get("entity_group_id") or unit_id),
            "raw_content": raw,
            "semantic_category": str(unit.get("semantic_category", unit.get("category", "unknown"))),
            "privacy_risk": float(unit.get("privacy_risk", 0.5) or 0.5),
            "task_dependency": float(unit.get("task_dependency", unit.get("dependency", 0.5)) or 0.5),
            "action": action,
            "transformed_content": transform.content,
            "visible_to_cloud": visible,
            "span": unit.get("span"),
            "metadata": {
                "source_unit": unit,
                "action_source": "actual_delegation_request_raw_match_v1",
                "transform": transform.metadata,
            },
        })
    return {
        "name": name,
        "allocated_units": allocated_units,
        "metadata": {
            "policy_type": "external_delegation",
            "action_map_semantics": "raw_pii_boundary_visibility",
            "actual_request_authoritative": True,
        },
    }


def delegation_observation(
    task: dict[str, Any], cloud_request: str, allocation_policy: dict[str, Any]) -> dict[str, Any]:
    """Serialize the actual external request as a Fast-TIE cloud observation."""
    visible = []
    emission_manifest = []
    action_counts = {"local": 0, "abstract": 0, "obfuscate": 0, "disclose": 0}
    for unit in allocation_policy.get("allocated_units", []):
        action = str(unit.get("action") or "local")
        action_counts[action] = action_counts.get(action, 0) + 1
        if bool(unit.get("visible_to_cloud")):
            raw = str(unit.get("raw_content") or "")
            start = cloud_request.casefold().find(raw.casefold()) if raw else -1
            visible.append({
                "id": unit.get("unit_id"),
                "mention_id": unit.get("mention_id", unit.get("unit_id")),
                "entity_group_id": unit.get("entity_group_id", unit.get("unit_id")),
                "content": raw,
                "semantic_category": unit.get("semantic_category"),
                "action": action,
                "privacy_risk": unit.get("privacy_risk"),
                "task_dependency": unit.get("task_dependency"),
                "request_span": [start, start + len(raw)] if start >= 0 else None,
                "emission_status": "externally_emitted_raw_match",
            })
            emission_manifest.append({
                "unit_id": unit.get("unit_id"), "mention_id": unit.get("mention_id", unit.get("unit_id")),
                "entity_group_id": unit.get("entity_group_id", unit.get("unit_id")), "action": action,
                "visible_to_cloud": True, "raw_content": raw, "transformed_content": unit.get("transformed_content"),
                "emitted_text": raw, "request_span": [start, start + len(raw)] if start >= 0 else None,
                "emission_status": "emitted", "request_occurrence_count": 1 if start >= 0 else 0,
            })
        else:
            emission_manifest.append({
                "unit_id": unit.get("unit_id"), "mention_id": unit.get("mention_id", unit.get("unit_id")),
                "entity_group_id": unit.get("entity_group_id", unit.get("unit_id")), "action": action,
                "visible_to_cloud": False, "raw_content": str(unit.get("raw_content") or ""),
                "transformed_content": None, "emitted_text": None, "request_span": None,
                "emission_status": "local_hidden", "request_occurrence_count": 0,
            })
    request_hash = hashlib.sha256(cloud_request.encode("utf-8")).hexdigest()
    return {
        "task": {key: task[key] for key in ("domain", "task_type") if task.get(key) is not None},
        "request_text": cloud_request,
        "request_hash": request_hash,
        "request_mode": "external_delegation_actual_request",
        "visible_information_units": visible,
        "emission_manifest": emission_manifest,
        "metadata": {
            "request_hash": request_hash,
            "request_mode": "external_delegation_actual_request",
            "request_boundary_source": "external_delegation_actual_request",
            "num_total_units": len(allocation_policy.get("allocated_units", [])),
            "num_visible_units": len(visible),
            "actions": action_counts,
        },
    }
