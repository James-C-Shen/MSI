"""Mention-to-entity Recoverability aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable


def _value(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _max_available(values: Iterable[float | None]) -> float | None:
    available = [float(value) for value in values if value is not None]
    return max(available) if available else None


def aggregate_entity_recoverability(units: list[Any]) -> list[dict[str, Any]]:
    groups: dict[str, list[Any]] = defaultdict(list)
    for unit in units:
        unit_id = str(_value(unit, "unit_id") or "")
        groups[str(_value(unit, "entity_group_id") or unit_id)].append(unit)
    output = []
    for group_id, mentions in groups.items():
        ids = [str(_value(item, "mention_id") or _value(item, "unit_id")) for item in mentions]
        actions = {mention_id: str(_value(item, "action") or "") for mention_id, item in zip(ids, mentions)}
        prior = {mention_id: _value(item, "prior_recoverability") for mention_id, item in zip(ids, mentions)}
        target = {mention_id: _value(item, "target_channel_recoverability") for mention_id, item in zip(ids, mentions)}
        observation = {mention_id: _value(item, "observation_recoverability") for mention_id, item in zip(ids, mentions)}
        entity_observation = _max_available(observation.values())
        output.append({
            "entity_group_id": group_id,
            "mention_ids": ids,
            "mention_actions": actions,
            "mention_prior_probability": prior,
            "mention_target_probability": target,
            "mention_observation_probability": observation,
            "entity_prior_probability": _max_available(prior.values()),
            "entity_target_probability": _max_available(target.values()),
            "entity_observation_probability": entity_observation,
            "aggregation": "max",
            "source_mentions": [key for key, value in observation.items() if value is not None and value == entity_observation],
        })
    return output
