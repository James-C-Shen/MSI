"""Deterministic mention-to-entity grouping for Information Units."""

from __future__ import annotations

import hashlib
import copy
import re
import unicodedata
from typing import Any

from te_msi.categories import normalize_semantic_category


ENTITY_GROUPING_METHOD = "exact_normalized_value_and_category_v1"
_AMBIGUOUS_VALUES = {
    "condition", "diagnosis", "doctor", "drug", "hospital", "medicine",
    "name", "patient", "person", "symptom", "test",
}
_SHORT_VALUE_CATEGORIES = {"age", "date", "duration", "gender", "severity"}


def normalize_entity_value(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def _get(unit: Any, key: str, default: Any = None) -> Any:
    if isinstance(unit, dict):
        return unit.get(key, default)
    return getattr(unit, key, default)


def _set(unit: Any, key: str, value: Any) -> None:
    if isinstance(unit, dict):
        unit[key] = value
    else:
        setattr(unit, key, value)


def _metadata(unit: Any) -> dict[str, Any]:
    value = _get(unit, "metadata")
    if not isinstance(value, dict):
        value = {}
        _set(unit, "metadata", value)
    return value


def _unit_id(unit: Any) -> str:
    return str(_get(unit, "unit_id", _get(unit, "id", _get(unit, "uid", ""))))


def _raw(unit: Any) -> str:
    return str(_get(unit, "raw_content", _get(unit, "text", "")) or "")


def _category(unit: Any, *, domain: str | None, task_type: str | None) -> str:
    return normalize_semantic_category(
        _get(unit, "semantic_category", _get(unit, "category", "unknown")),
        text=_raw(unit),
        domain=domain,
        task_type=task_type,
    )


def _stable_group_id(category: str, normalized_value: str, mention_id: str | None = None) -> tuple[str, str]:
    payload = f"{category}\0{normalized_value}"
    if mention_id is not None:
        payload += f"\0mention:{mention_id}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"E_{category}_{digest[:12]}", digest


def _can_group(normalized_value: str, category: str) -> bool:
    if not normalized_value or normalized_value.startswith("<local:"):
        return False
    if normalized_value in _AMBIGUOUS_VALUES:
        return False
    compact = re.sub(r"\W+", "", normalized_value)
    return len(compact) >= 3 or category in _SHORT_VALUE_CATEGORIES


def assign_entity_groups(
    units: list[Any],
    *,
    domain: str | None = None,
    task_type: str | None = None,
) -> list[Any]:
    """Add stable mention/entity IDs without changing spans or unit ordering."""

    group_members: dict[str, list[str]] = {}
    prepared: list[tuple[Any, str, str, str, str]] = []
    for unit in units:
        mention_id = str(_get(unit, "mention_id") or _unit_id(unit))
        category = _category(unit, domain=domain, task_type=task_type)
        normalized_value = normalize_entity_value(_raw(unit))
        groupable = _can_group(normalized_value, category)
        entity_group_id, value_hash = _stable_group_id(
            category,
            normalized_value,
            None if groupable else mention_id,
        )
        _set(unit, "mention_id", mention_id)
        _set(unit, "entity_group_id", entity_group_id)
        group_members.setdefault(entity_group_id, []).append(mention_id)
        prepared.append((unit, mention_id, entity_group_id, value_hash, normalized_value))

    for unit, mention_id, entity_group_id, value_hash, normalized_value in prepared:
        metadata = _metadata(unit)
        metadata["entity_grouping"] = {
            "method": ENTITY_GROUPING_METHOD,
            "normalized_value_hash": value_hash,
            "mention_count": len(group_members[entity_group_id]),
            "groupable": _can_group(normalized_value, _category(unit, domain=domain, task_type=task_type)),
            "mention_id": mention_id,
        }
    return units


def expand_repeated_mentions(units: list[dict[str, Any]], prompt: str) -> list[dict[str, Any]]:
    """Materialize exact repeated source occurrences that an extractor emitted only once."""
    expanded = list(units)
    value_categories: dict[str, set[str]] = {}
    occupied_spans: list[tuple[int, int]] = []
    for unit in units:
        normalized = normalize_entity_value(unit.get("raw_content"))
        category = normalize_semantic_category(
            unit.get("semantic_category"), text=str(unit.get("raw_content", ""))
        )
        value_categories.setdefault(normalized, set()).add(category)
        span = unit.get("span")
        if isinstance(span, (list, tuple)) and len(span) == 2:
            occupied_spans.append((int(span[0]), int(span[1])))
    occupied = {
        (normalize_entity_value(unit.get("raw_content")), normalize_semantic_category(unit.get("semantic_category")), tuple(unit.get("span") or ()))
        for unit in units
    }
    for unit in list(units):
        raw = str(unit.get("raw_content", "") or "")
        source_span = unit.get("span")
        if not isinstance(source_span, (list, tuple)) or len(source_span) != 2:
            continue
        category = normalize_semantic_category(unit.get("semantic_category"), text=raw)
        normalized = normalize_entity_value(raw)
        if (
            not _can_group(normalized, category)
            or not raw
            # A repeated surface form with multiple observed meanings (for
            # example ``Island`` as location and attraction preference) is
            # not safe to propagate to unlabelled occurrences.
            or len(value_categories.get(normalized, ())) != 1
        ):
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(raw)}(?!\w)", re.IGNORECASE) if raw.isascii() else re.compile(re.escape(raw))
        missing = [
            match.span()
            for match in pattern.finditer(prompt)
            if (normalized, category, tuple(match.span())) not in occupied
            # Never create a synthetic mention inside or across a mention
            # already produced by the parser.  Existing coverage is enough
            # for boundary sanitization and avoids fabricated crossings.
            and not any(
                match.start() < occupied_end and occupied_start < match.end()
                for occupied_start, occupied_end in occupied_spans
            )
        ]
        for index, span in enumerate(missing, start=2):
            clone = copy.deepcopy(unit)
            source_id = str(unit.get("id", unit.get("unit_id", "I")))
            clone["id"] = f"{source_id}_M{index}"
            clone["span"] = list(span)
            clone["raw_content"] = prompt[span[0]:span[1]]
            clone.setdefault("metadata", {})["repeated_mention_expansion"] = {
                "method": "exact_source_occurrence_v1",
                "source_unit_id": source_id,
            }
            expanded.append(clone)
            occupied.add((normalized, category, tuple(span)))
            occupied_spans.append(tuple(span))
    return sorted(expanded, key=lambda unit: ((unit.get("span") or [10**9])[0], str(unit.get("id", ""))))


def summarize_entity_action_conflicts(units: list[Any]) -> list[dict[str, Any]]:
    groups: dict[str, list[Any]] = {}
    for unit in units:
        group_id = str(_get(unit, "entity_group_id", ""))
        if group_id:
            groups.setdefault(group_id, []).append(unit)
    conflicts: list[dict[str, Any]] = []
    for group_id, members in sorted(groups.items()):
        actions = sorted({str(getattr(_get(unit, "action", ""), "value", _get(unit, "action", ""))) for unit in members})
        if len(actions) <= 1:
            continue
        conflicts.append(
            {
                "entity_group_id": group_id,
                "actions": actions,
                "mention_ids": sorted(str(_get(unit, "mention_id", _unit_id(unit))) for unit in members),
            }
        )
    return conflicts
