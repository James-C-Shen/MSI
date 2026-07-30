"""Overlap component analysis and deterministic replacement resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.parser.entity_grouping import normalize_entity_value


STRUCTURAL_PARENT_CATEGORIES = {
    "background", "constraint", "court_conclusion", "fact_pattern", "medical_history",
    "party_argument", "preference", "prompt_context", "statutory_definition",
    "task_goal", "legal_reasoning", "legal_rule",
}

# These categories describe one semantically complete value even when a
# secondary extractor also finds smaller mentions inside it.  For allocation
# purposes the complete value is the atom and the nested fragments are audit
# children, not independent disclosure decisions.
COMPOSITE_VALUE_CATEGORIES = {
    "address", "case_citation", "email_address", "id_doc", "lab_result",
    "phone", "statute_citation", "url", "vital_sign",
}

ATOMIC_LEAF_CATEGORIES = {
    "age", "asset", "attraction_preference", "budget", "city", "date", "debt",
    "departure_time", "destination", "diagnosis", "duration", "email_address",
    "gender", "holding_slot", "hospital", "income", "lab_result", "location",
    "medication", "organization", "person_name", "phone", "route_destination",
    "route_origin", "symptom", "travel_date", "trip_duration", "url", "vital_sign",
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


def annotate_nested_hierarchy(units: list[Any]) -> dict[str, Any]:
    """Attach direct parent/child relations and select non-nested allocation atoms.

    The parser keeps structural parents for explainability, but allocation must
    never make an independent action decision for both a container and content
    nested inside it.  Selection is deterministic:

    * broad structural containers yield to their precise children;
    * a complete composite value yields no fragments;
    * same-category nesting keeps the longer, more informative mention;
    * otherwise the longer mention is the allocation representative.

    Crossing overlaps are intentionally not rewritten here; request emission
    preserves its stricter crossing-overlap guard.
    """

    by_id = {unit_id(unit): unit for unit in units}
    spans = {candidate: unit_span(unit) for candidate, unit in by_id.items()}
    categories = {
        candidate: normalize_semantic_category(
            _value(unit, "semantic_category", _value(unit, "category", "unknown")),
            text=str(_value(unit, "raw_content", _value(unit, "text", ""))),
        )
        for candidate, unit in by_id.items()
    }
    all_parents: dict[str, set[str]] = {candidate: set() for candidate in by_id}
    all_children: dict[str, set[str]] = {candidate: set() for candidate in by_id}
    for parent_id, parent_span in spans.items():
        if parent_span is None:
            continue
        for child_id, child_span in spans.items():
            if child_id == parent_id or child_span is None or child_span == parent_span:
                continue
            if parent_span[0] <= child_span[0] and parent_span[1] >= child_span[1]:
                all_children[parent_id].add(child_id)
                all_parents[child_id].add(parent_id)

    direct_children: dict[str, set[str]] = {candidate: set() for candidate in by_id}
    direct_parents: dict[str, set[str]] = {candidate: set() for candidate in by_id}
    for parent_id, descendants in all_children.items():
        for child_id in descendants:
            # A direct edge has no third unit strictly between this pair.
            intermediate = any(
                middle_id in descendants and child_id in all_children[middle_id]
                for middle_id in descendants
                if middle_id != child_id
            )
            if not intermediate:
                direct_children[parent_id].add(child_id)
                direct_parents[child_id].add(parent_id)

    eligible = set(by_id)
    suppressed_by: dict[str, tuple[str, str]] = {}
    nested_pairs = 0
    for parent_id in sorted(by_id, key=lambda item: (spans[item] or (10**9, 10**9), item)):
        # Resolve every ancestor/descendant pair, not only direct edges.  A
        # three-level chain can otherwise leave both the outer composite and
        # the innermost mention eligible after the middle node is suppressed.
        for child_id in sorted(all_children[parent_id]):
            nested_pairs += 1
            parent_category = categories[parent_id]
            child_category = categories[child_id]
            parent_text = str(_value(by_id[parent_id], "raw_content", _value(by_id[parent_id], "text", "")))
            if child_category == "holding_slot":
                loser, winner, reason = parent_id, child_id, "target_slot_must_remain_atomic"
            elif parent_category in STRUCTURAL_PARENT_CATEGORIES or (
                parent_category == "statutory_provision" and len(parent_text) > 96
            ):
                loser, winner, reason = parent_id, child_id, "structural_parent_yields_to_child"
            elif parent_category in COMPOSITE_VALUE_CATEGORIES or parent_category == child_category:
                loser, winner, reason = child_id, parent_id, "nested_fragment_merged_into_complete_value"
            elif child_category in STRUCTURAL_PARENT_CATEGORIES:
                loser, winner, reason = child_id, parent_id, "nested_structural_fragment_yields_to_parent"
            elif child_category in ATOMIC_LEAF_CATEGORIES:
                loser, winner, reason = parent_id, child_id, "precise_child_yields_from_broad_parent"
            else:
                loser, winner, reason = child_id, parent_id, "nested_mention_merged_into_longer_value"
            eligible.discard(loser)
            suppressed_by.setdefault(loser, (winner, reason))

    def crossing_priority(candidate: str) -> int:
        category = categories[candidate]
        text = str(_value(by_id[candidate], "raw_content", _value(by_id[candidate], "text", "")))
        metadata = _value(by_id[candidate], "metadata", {}) or {}
        if category == "holding_slot":
            return 1000
        if category in COMPOSITE_VALUE_CATEGORIES:
            return 900
        if category in ATOMIC_LEAF_CATEGORIES:
            return 800
        if category in STRUCTURAL_PARENT_CATEGORIES or (
            category == "statutory_provision" and len(text) > 96
        ):
            if isinstance(metadata, dict) and metadata.get("source") == "residual_atom":
                # Constraint/preference residuals carry the operative guard;
                # task-goal residuals are usually framing text around it.
                return 130 if category in {"constraint", "preference"} else 120
            return 100
        return 500

    # Resolve only clear crossing priority differences.  Equal-priority
    # precise entities remain for the strict request-boundary guard rather
    # than being discarded arbitrarily.
    ordered_ids = sorted(by_id, key=lambda item: (spans[item] or (10**9, 10**9), item))
    for index, left_id in enumerate(ordered_ids):
        if left_id not in eligible:
            continue
        for right_id in ordered_ids[index + 1:]:
            if right_id not in eligible or classify_overlap(by_id[left_id], by_id[right_id]) != "crossing":
                continue
            left_priority, right_priority = crossing_priority(left_id), crossing_priority(right_id)
            if left_priority == right_priority:
                left_metadata = _value(by_id[left_id], "metadata", {}) or {}
                right_metadata = _value(by_id[right_id], "metadata", {}) or {}
                both_residual = (
                    isinstance(left_metadata, dict)
                    and isinstance(right_metadata, dict)
                    and left_metadata.get("source") == "residual_atom"
                    and right_metadata.get("source") == "residual_atom"
                )
                if not both_residual:
                    continue
                left_span, right_span = spans[left_id], spans[right_id]
                left_length = left_span[1] - left_span[0] if left_span else 0
                right_length = right_span[1] - right_span[0] if right_span else 0
                if left_length == right_length:
                    continue
                winner, loser = (
                    (left_id, right_id) if left_length > right_length else (right_id, left_id)
                )
            else:
                winner, loser = (
                    (left_id, right_id) if left_priority > right_priority else (right_id, left_id)
                )
            eligible.discard(loser)
            suppressed_by.setdefault(loser, (winner, "crossing_overlap_priority_resolution"))

    for candidate, unit in by_id.items():
        metadata = unit.setdefault("metadata", {}) if isinstance(unit, dict) else unit.metadata
        winner = suppressed_by.get(candidate)
        metadata["iu_hierarchy"] = {
            "parent_unit_ids": sorted(direct_parents[candidate]),
            "child_unit_ids": sorted(direct_children[candidate]),
            "ancestor_unit_ids": sorted(all_parents[candidate]),
            "descendant_unit_ids": sorted(all_children[candidate]),
            "is_atomic": candidate in eligible,
            "allocation_eligible": candidate in eligible,
            "suppressed_by_unit_id": winner[0] if winner else None,
            "suppression_reason": winner[1] if winner else None,
        }

    return {
        "nested_pair_count": nested_pairs,
        "parent_unit_count": sum(bool(children) for children in direct_children.values()),
        "child_unit_count": sum(bool(parents) for parents in direct_parents.values()),
        "atomic_unit_count": len(eligible),
        "suppressed_unit_count": len(by_id) - len(eligible),
    }


def select_allocation_units(units: list[Any]) -> list[Any]:
    """Return parser-selected allocation atoms, preserving legacy unannotated units."""

    selected: list[Any] = []
    for unit in units:
        metadata = _value(unit, "metadata", {}) or {}
        hierarchy = metadata.get("iu_hierarchy") if isinstance(metadata, dict) else None
        if not isinstance(hierarchy, dict) or hierarchy.get("allocation_eligible", True):
            selected.append(unit)
    return selected


def suppress_structural_overlap_parents(units: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove broad canonical candidates before policy assignment while preserving audit records."""
    suppressed: dict[str, dict[str, Any]] = {}
    for unit in units:
        hierarchy = (unit.get("metadata") or {}).get("iu_hierarchy") or {}
        if hierarchy.get("allocation_eligible") is False:
            suppressed[unit_id(unit)] = {
                "unit_id": unit_id(unit),
                "reason": hierarchy.get("suppression_reason") or "parser_nested_atomization",
                "child_unit_ids": list(hierarchy.get("child_unit_ids") or []),
                "suppressed_by_unit_id": hierarchy.get("suppressed_by_unit_id"),
                "semantic_category": normalize_semantic_category(
                    unit.get("semantic_category"), text=str(unit.get("raw_content", ""))
                ),
                "span": list(unit_span(unit)) if unit_span(unit) is not None else None,
            }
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
        if children and unit_id(parent) not in suppressed:
            suppressed[unit_id(parent)] = {
                "unit_id": unit_id(parent),
                "reason": "structural_parent_contains_precise_mentions",
                "child_unit_ids": sorted(children),
                "semantic_category": parent_category,
                "span": list(parent_span),
            }
    return [unit for unit in units if unit_id(unit) not in suppressed], list(suppressed.values())
