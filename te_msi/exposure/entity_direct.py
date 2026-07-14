"""Entity-level max aggregation over mention-level direct visibility."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def aggregate_entity_direct_exposure(unit_exposures: list[Any]) -> list[dict[str, Any]]:
    groups: dict[str, list[Any]] = defaultdict(list)
    for unit in unit_exposures:
        value = unit.to_dict() if hasattr(unit, "to_dict") else dict(unit)
        group_id = str(value.get("entity_group_id") or value.get("metadata", {}).get("entity_group_id") or value.get("unit_id"))
        groups[group_id].append(value)
    records: list[dict[str, Any]] = []
    for group_id, mentions in sorted(groups.items()):
        direct = {str(item["mention_id"] if item.get("mention_id") else item["unit_id"]): float(item["direct_visibility"]) for item in mentions}
        actions = {str(item.get("mention_id") or item["unit_id"]): str(item.get("action", "")) for item in mentions}
        entity_direct = max(direct.values(), default=0.0)
        local_ids = [mention_id for mention_id, action in actions.items() if action == "local"]
        visible_ids = [mention_id for mention_id, action in actions.items() if action != "local"]
        records.append({
            "entity_group_id": group_id,
            "semantic_category": str(mentions[0].get("semantic_category", "unknown")),
            "mention_ids": sorted(direct),
            "mention_count": len(mentions),
            "actions": actions,
            "mention_direct_visibility": direct,
            "entity_direct_visibility": entity_direct,
            "aggregation": "max",
            "visible_mention_ids": sorted(visible_ids),
            "local_mention_ids": sorted(local_ids),
            "raw_found_in_request": entity_direct == 1.0,
            "entity_privacy_risk": max(float(item.get("privacy_risk", 0.0)) for item in mentions),
            "entity_task_dependency": max(float(item.get("task_dependency", 0.0)) for item in mentions),
            "exposure_reason": "visible_duplicate_mention" if local_ids and visible_ids and entity_direct == 1.0 else "max_mention_direct_visibility",
        })
    return records


def compare_mention_entity_exposure(unit_exposures: list[Any]) -> dict[str, Any]:
    mention_values = [float((item.to_dict() if hasattr(item, "to_dict") else item)["direct_visibility"]) for item in unit_exposures]
    entities = aggregate_entity_direct_exposure(unit_exposures)
    entity_values = [float(item["entity_direct_visibility"]) for item in entities]
    mention_count, entity_count = len(mention_values), len(entity_values)
    repeated_mention_ratio = (mention_count - entity_count) / mention_count if mention_count else 0.0
    mention_mean = sum(mention_values) / mention_count if mention_count else 0.0
    entity_mean = sum(entity_values) / entity_count if entity_count else 0.0
    return {
        "mention_count": mention_count,
        "entity_count": entity_count,
        "duplicate_entity_count": sum(item["mention_count"] > 1 for item in entities),
        "repeated_mention_count": mention_count - entity_count,
        "mention_mean_direct_visibility": mention_mean,
        "entity_mean_direct_visibility": entity_mean,
        "mention_entity_direct_delta": mention_mean - entity_mean,
        "repeated_mention_ratio": repeated_mention_ratio,
        # Backward-compatible alias. This is structural redundancy, not a
        # measured percentage overestimate of exposure.
        "repeated_entity_overcount_ratio": repeated_mention_ratio,
    }
