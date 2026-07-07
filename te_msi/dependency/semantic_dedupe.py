"""Semantic deduplication for parsed travel Information Units."""

from __future__ import annotations

from te_msi.dependency.category_normalizer import normalize_iu_category
from te_msi.dependency.slot_aligner import align_iu_to_slots
from te_msi.dependency.travel_schema import TravelTaskSchema


def _text(unit) -> str:
    return str(getattr(unit, "text", getattr(unit, "raw_content", "")))


def _category(unit) -> str:
    return normalize_iu_category(str(getattr(unit, "category", getattr(unit, "semantic_category", ""))))


def _span(unit) -> tuple[int | None, int | None]:
    return getattr(unit, "start", None), getattr(unit, "end", None)


def _overlap_ratio(a, b) -> float:
    a_start, a_end = _span(a)
    b_start, b_end = _span(b)
    if None in (a_start, a_end, b_start, b_end):
        return 0.0
    overlap = max(0, min(a_end, b_end) - max(a_start, b_start))
    shorter = max(1, min(a_end - a_start, b_end - b_start))
    return overlap / shorter


def _is_containment_duplicate(a, b) -> bool:
    a_text = _text(a).lower()
    b_text = _text(b).lower()
    return a_text in b_text or b_text in a_text


def _same_slots(a, b, schema: TravelTaskSchema, prompt: str, units: list) -> bool:
    return bool(
        set(align_iu_to_slots(a, schema, prompt=prompt, all_units=units))
        & set(align_iu_to_slots(b, schema, prompt=prompt, all_units=units))
    )


def _prefer(a, b):
    return a if len(_text(a)) >= len(_text(b)) else b


def _should_merge(a, b, schema: TravelTaskSchema, prompt: str, units: list) -> bool:
    if _category(a) != _category(b) and not _same_slots(a, b, schema, prompt, units):
        return False
    if _text(a).lower() == _text(b).lower():
        return True
    if _category(a) == "hotel_feature" and not _is_containment_duplicate(a, b):
        return False
    if {_category(a), _category(b)} == {"health_cond", "accessibility_need"}:
        return False
    if _is_containment_duplicate(a, b):
        return True
    return _same_slots(a, b, schema, prompt, units) and _overlap_ratio(a, b) >= 0.6


def semantic_dedupe_units(
    units: list,
    schema: TravelTaskSchema,
    prompt: str = "",
) -> list:
    """Deduplicate IUs before Shapley computation."""
    kept: list = []
    for unit in sorted(units, key=lambda item: (getattr(item, "start", 10**9) or 10**9, _text(item))):
        replacement_index: int | None = None
        discard = False
        for idx, existing in enumerate(kept):
            if _should_merge(existing, unit, schema, prompt, units):
                preferred = _prefer(existing, unit)
                if preferred is existing:
                    discard = True
                else:
                    replacement_index = idx
                break
        if discard:
            continue
        if replacement_index is not None:
            kept[replacement_index] = unit
        else:
            kept.append(unit)
    return sorted(kept, key=lambda item: (getattr(item, "start", 10**9) or 10**9, _text(item)))

