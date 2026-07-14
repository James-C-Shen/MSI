"""Raw-free target locators for Recoverability attacks."""

from __future__ import annotations

from typing import Any

from te_msi.audit.utils import normalize_text, stable_hash


def _safe_id(value: Any) -> str:
    return stable_hash(str(value or "missing"))[:12]


def build_target_locator(
    row: dict[str, Any], unit: dict[str, Any], *, mode: str = "request_only", window_chars: int = 160,
) -> dict[str, Any]:
    if mode not in {"request_only", "masked_source"}:
        raise ValueError(f"Unknown target locator mode: {mode}")
    unit_id = str(unit.get("mention_id") or unit.get("unit_id") or unit.get("id") or "")
    locator = {
        "mode": mode,
        "mention_ref": _safe_id(unit_id),
        "entity_ref": _safe_id(unit.get("entity_group_id") or unit_id),
        "semantic_category": str(unit.get("semantic_category") or unit.get("category") or "unknown"),
        "action": str(unit.get("action") or "unknown"),
        "transform_strategy": str(
            ((unit.get("metadata") or {}).get("transform") or (unit.get("metadata") or {})).get("strategy")
            or "unknown"
        ),
        "task_role": str(unit.get("role") or "unknown"),
        "emission_status": None,
    }
    manifest = next((
        record for record in row.get("request_emission_manifest", [])
        if str(record.get("mention_id") or record.get("unit_id") or "") == unit_id
    ), None)
    if manifest: locator["emission_status"] = manifest.get("emission_status")
    if mode == "request_only":
        return locator
    source = str(row.get("prompt") or row.get("original_prompt") or "")
    raw = str(unit.get("raw_content") or "")
    units = (row.get("allocation_policy") or {}).get("allocated_units") or []
    replacements = []
    for other in units:
        span = other.get("span")
        if not isinstance(span, (list, tuple)) or len(span) != 2: continue
        try: start, end = int(span[0]), int(span[1])
        except (TypeError, ValueError): continue
        if 0 <= start < end <= len(source):
            other_id = str(other.get("mention_id") or other.get("unit_id") or other.get("id") or "")
            replacements.append((start, end, "<TARGET>" if other_id == unit_id else "<PRIVATE>"))
    masked = source
    for start, end, replacement in sorted(replacements, reverse=True):
        masked = masked[:start] + replacement + masked[end:]
    if "<TARGET>" not in masked and raw:
        index = normalize_text(masked).find(normalize_text(raw))
        if index >= 0: masked = masked[:index] + "<TARGET>" + masked[index + len(raw):]
    marker = masked.find("<TARGET>")
    if marker < 0: masked = "<TARGET> [source location unavailable]"; marker = 0
    start=max(0,marker-window_chars); end=min(len(masked),marker+len("<TARGET>")+window_chars)
    excerpt=masked[start:end]
    if raw and normalize_text(raw) in normalize_text(excerpt):
        # Case-insensitive and punctuation-normalized matching is validated
        # below.  If exact replacement cannot remove it, fail closed rather
        # than returning a potentially leaky locator.
        excerpt = excerpt.replace(raw, "<TARGET>")
    if raw and normalize_text(raw) in normalize_text(excerpt):
        excerpt = "<TARGET> [masked source context withheld: ambiguous span]"
    locator["masked_source_locator"] = excerpt
    locator["target_marker_present"] = "<TARGET>" in excerpt
    locator["raw_target_present"] = bool(raw and normalize_text(raw) in normalize_text(excerpt))
    return locator
