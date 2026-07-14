"""Overlap component analysis and deterministic replacement resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.parser.entity_grouping import normalize_entity_value


STRUCTURAL_PARENT_CATEGORIES = {
    "background", "constraint", "fact_pattern", "medical_history", "prompt_context",
    "task_goal", "legal_reasoning", "legal_rule", "party_argument",
}


@dataclass(frozen=True)
class OverlapPair:
    left_id: str
    right_id: str
    kind: str


def _value(unit: Any, key: str, default: Any = None) -> Any:
    return unit.get(key, default) if isinstance(unit, dict) else getattr(unit, key, default)


def unit_id(unit: Any) -> str:
    return str(_value(unit, "unit_id", _value(unit, "id", _value(unit, "uid", ""))))


def unit_span(unit: Any) -> tuple[int, int] | None:
    span = _value(unit, "span")
    if span is None:
        start, end = _value(unit, "start"), _value(unit, "end")
        span = (start, end) if start is not None and end is not None else None
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return None
    return int(span[0]), int(span[1])


def classify_overlap(left: Any, right: Any) -> str:
    a, b = unit_span(left), unit_span(right)
    if a is None or b is None or a[1] <= b[0] or b[1] <= a[0]:
        return "disjoint"
    left_text = normalize_entity_value(_value(left, "raw_content", _value(left, "text", "")))
    right_text = normalize_entity_value(_value(right, "raw_content", _value(right, "text", "")))
    left_category = normalize_semantic_category(_value(left, "semantic_category", _value(left, "category", "unknown")))
    right_category = normalize_semantic_category(_value(right, "semantic_category", _value(right, "category", "unknown")))
    if a == b and left_text == right_text:
        return "exact_duplicate" if left_category == right_category else "same_span_category_conflict"
    if (a[0] <= b[0] and a[1] >= b[1]) or (b[0] <= a[0] and b[1] >= a[1]):
        return "nested"
    return "crossing"


def assign_overlap_components(units: list[Any]) -> dict[str, Any]:
    adjacency: dict[str, set[str]] = {unit_id(unit): set() for unit in units}
    pairs: list[OverlapPair] = []
    by_id = {unit_id(unit): unit for unit in units}
    for index, left in enumerate(units):
        for right in units[index + 1:]:
            kind = classify_overlap(left, right)
            if kind == "disjoint":
                continue
            left_id, right_id = unit_id(left), unit_id(right)
            adjacency[left_id].add(right_id)
            adjacency[right_id].add(left_id)
            pairs.append(OverlapPair(left_id, right_id, kind))

    components: list[dict[str, Any]] = []
    visited: set[str] = set()
    for candidate in sorted(adjacency):
        if candidate in visited or not adjacency[candidate]:
            continue
        stack, members = [candidate], []
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            members.append(current)
            stack.extend(sorted(adjacency[current] - visited, reverse=True))
        component_id = f"O{len(components) + 1}"
        kinds = sorted({pair.kind for pair in pairs if pair.left_id in members and pair.right_id in members})
        components.append({"overlap_component_id": component_id, "unit_ids": sorted(members), "kinds": kinds})
        for member in members:
            unit = by_id[member]
            metadata = unit.setdefault("metadata", {}) if isinstance(unit, dict) else unit.metadata
            metadata["overlap_resolution"] = {
                "overlap_component_id": component_id,
                "component_kinds": kinds,
                "overlapping_unit_ids": sorted(adjacency[member]),
            }
    return {
        "components": components,
        "pairs": [pair.__dict__ for pair in pairs],
        "pair_counts": {kind: sum(pair.kind == kind for pair in pairs) for kind in (
            "exact_duplicate", "same_span_category_conflict", "nested", "crossing"
        )},
    }


def suppress_structural_overlap_parents(units: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove broad canonical candidates before policy assignment while retaining audit records."""
    suppressed: dict[str, dict[str, Any]] = {}
    for parent in units:
        parent_span = unit_span(parent)
        parent_category = normalize_semantic_category(parent.get("semantic_category"), text=str(parent.get("raw_content", "")))
        if parent_span is None or parent_category not in STRUCTURAL_PARENT_CATEGORIES:
            continue
        children = []
        for child in units:
            child_span = unit_span(child)
            if child is parent or child_span is None:
                continue
            if parent_span[0] <= child_span[0] and parent_span[1] >= child_span[1] and parent_span != child_span:
                children.append(unit_id(child))
        if children:
            suppressed[unit_id(parent)] = {
                "unit_id": unit_id(parent),
                "reason": "structural_parent_contains_precise_mentions",
                "child_unit_ids": sorted(children),
                "semantic_category": parent_category,
                "span": list(parent_span),
            }
    return [unit for unit in units if unit_id(unit) not in suppressed], list(suppressed.values())
