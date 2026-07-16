"""Entity-level max aggregation over mention-level Fast-TIE features."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def _as_dict(unit: Any) -> dict[str, Any]:
    return unit.to_dict() if hasattr(unit, "to_dict") else dict(unit)


def _max_value(mentions: list[dict[str, Any]], key: str) -> float:
    return max((float(item.get(key, 0.0) or 0.0) for item in mentions), default=0.0)


def aggregate_entity_exposure(unit_exposures: list[Any]) -> list[dict[str, Any]]:
    """Aggregate the complete Fast-TIE feature vector at entity level.

    Mention features remain untouched. Every entity component is a maximum
    over its mentions, and risk-weighted components are recomputed from those
    maxima so repeated mentions cannot add exposure mass.
    """

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in unit_exposures:
        value = _as_dict(unit)
        group_id = str(
            value.get("entity_group_id")
            or value.get("metadata", {}).get("entity_group_id")
            or value.get("unit_id")
        )
        groups[group_id].append(value)

    records: list[dict[str, Any]] = []
    for group_id, mentions in sorted(groups.items()):
        mention_ids = [str(item.get("mention_id") or item["unit_id"]) for item in mentions]
        direct = {
            str(item.get("mention_id") or item["unit_id"]): float(item.get("direct_visibility", 0.0) or 0.0)
            for item in mentions
        }
        actions = {
            str(item.get("mention_id") or item["unit_id"]): str(item.get("action", ""))
            for item in mentions
        }
        entity_direct = max(direct.values(), default=0.0)
        local_ids = [mention_id for mention_id, action in actions.items() if action == "local"]
        visible_ids = [mention_id for mention_id, action in actions.items() if action != "local"]
        representative = sorted(
            mentions,
            key=lambda item: (
                -float(item.get("learnable_exposure", 0.0) or 0.0),
                str(item.get("mention_id") or item.get("unit_id")),
            ),
        )[0]
        semantic_categories = sorted({str(item.get("semantic_category", "unknown")) for item in mentions})
        entity_risk = _max_value(mentions, "privacy_risk")
        entity_dependency = _max_value(mentions, "task_dependency")
        entity_learnable = _max_value(mentions, "learnable_exposure")
        entity_recoverability = _max_value(mentions, "recoverability")
        entity_observation_recoverability = _max_value(mentions, "observation_recoverability")
        entity_semantic = _max_value(mentions, "semantic_preservation")
        entity_indirect = _max_value(mentions, "indirect_inference")
        entity_sensitive = entity_risk * entity_learnable
        entity_avoidable_risk_mass = entity_risk * max(0.0, 1.0 - entity_dependency)
        entity_avoidable = entity_avoidable_risk_mass * entity_learnable
        max_contributors = {
            key: [
                str(item.get("mention_id") or item.get("unit_id"))
                for item in mentions
                if float(item.get(key, 0.0) or 0.0) == value
            ]
            for key, value in {
                "learnable_exposure": entity_learnable,
                "recoverability": entity_recoverability,
                "direct_visibility": entity_direct,
                "semantic_preservation": entity_semantic,
                "indirect_inference": entity_indirect,
            }.items()
        }
        representative_id = str(representative.get("mention_id") or representative.get("unit_id"))
        records.append({
            "entity_group_id": group_id,
            "semantic_category": str(representative.get("semantic_category", "unknown")),
            "semantic_categories": semantic_categories,
            "mention_ids": sorted(mention_ids),
            "mention_count": len(mentions),
            "mention_actions": actions,
            "actions": actions,
            "mention_direct_visibility": direct,
            "entity_direct_visibility": entity_direct,
            "entity_recoverability": entity_recoverability,
            "entity_observation_recoverability": entity_observation_recoverability,
            "entity_semantic_preservation": entity_semantic,
            "entity_indirect_inference": entity_indirect,
            "entity_learnable_exposure": entity_learnable,
            "entity_privacy_risk": entity_risk,
            "entity_task_dependency": entity_dependency,
            "entity_sensitive_exposure": entity_sensitive,
            "entity_avoidable_risk_mass": entity_avoidable_risk_mass,
            "entity_avoidable_exposure": entity_avoidable,
            "aggregation": "max",
            "visible_mention_ids": sorted(visible_ids),
            "local_mention_ids": sorted(local_ids),
            "raw_found_in_request": entity_direct == 1.0,
            "representative_mention_id": representative_id,
            "source_mention_id": representative_id,
            "max_contributors": max_contributors,
            "metadata": {
                "representative_mention_id": representative_id,
                "source_mention_id": representative_id,
                "max_contributors": max_contributors,
                "aggregation": "max",
            },
            "exposure_reason": (
                "visible_duplicate_mention"
                if local_ids and visible_ids and entity_direct == 1.0
                else "max_mention_direct_visibility"
            ),
        })
    return records


def aggregate_entity_direct_exposure(unit_exposures: list[Any]) -> list[dict[str, Any]]:
    """Backward-compatible name for the complete entity aggregation."""

    return aggregate_entity_exposure(unit_exposures)


def compare_mention_entity_exposure(unit_exposures: list[Any]) -> dict[str, Any]:
    values = [_as_dict(item) for item in unit_exposures]
    mention_values = [float(item.get("direct_visibility", 0.0) or 0.0) for item in values]
    entities = aggregate_entity_exposure(values)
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
