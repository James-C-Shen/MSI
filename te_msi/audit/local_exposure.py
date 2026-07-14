"""Explain why a LOCAL mention's raw value appears at the cloud boundary."""

from __future__ import annotations

from typing import Any

from te_msi.pipeline.request_emission import text_occurrence_count


def _span(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    return int(value[0]), int(value[1])


def classify_local_raw_exposure(
    unit: dict[str, Any],
    entity_group: list[dict[str, Any]],
    request_text: str,
    emission_manifest: list[dict[str, Any]],
    all_units: list[dict[str, Any]],
    *,
    instruction: str = "",
    system_prompt: str = "",
    answer_options: Any = None,
) -> dict[str, Any]:
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    raw = str(unit.get("raw_content", "") or "")
    records = {str(item.get("unit_id")): item for item in emission_manifest}
    record = records.get(unit_id, {})
    generic_values = {str(unit.get("semantic_category", "")).casefold(), "hospital", "drug", "person", "diagnosis"}
    if not raw:
        return {"leak_class": "no_leak", "explaining_unit_ids": [], "confidence": 1.0}
    if text_occurrence_count(request_text, raw) == 0:
        # Direct Visibility intentionally treats a complete raw substring as
        # visible, including a generic singular token inside a plural word.
        # Preserve that rule and classify the parser-level lexical ambiguity.
        if raw.casefold() in request_text.casefold() and raw.casefold() in generic_values:
            return {"leak_class": "generic_category_value_collision", "explaining_unit_ids": [], "confidence": 0.9}
        return {"leak_class": "no_leak", "explaining_unit_ids": [], "confidence": 1.0}
    if record.get("emission_status") not in {"local_hidden", "suppressed_by_overlap_resolution"}:
        return {"leak_class": "reconstruction_error", "explaining_unit_ids": [], "confidence": 1.0}

    visible_duplicates = [
        str(other.get("unit_id", other.get("id", ""))) for other in entity_group
        if str(other.get("unit_id", other.get("id", ""))) != unit_id
        and bool(other.get("visible_to_cloud"))
        and records.get(str(other.get("unit_id", other.get("id", ""))), {}).get("emission_status") in {
            "emitted", "merged_with_equivalent_unit", "emitted_via_equivalent_mention",
        }
    ]
    if visible_duplicates:
        return {"leak_class": "duplicate_entity_visible_elsewhere", "explaining_unit_ids": visible_duplicates, "confidence": 1.0}

    child = _span(unit.get("span"))
    parents: list[str] = []
    if child:
        for other in all_units:
            other_id = str(other.get("unit_id", other.get("id", "")))
            parent = _span(other.get("span"))
            other_record = records.get(other_id, {})
            if other_id != unit_id and parent and parent[0] <= child[0] and parent[1] >= child[1] and bool(other.get("visible_to_cloud")):
                if raw.casefold() in str(other_record.get("emitted_text", "")).casefold():
                    parents.append(other_id)
    if parents:
        return {"leak_class": "visible_parent_contains_local_child", "explaining_unit_ids": parents, "confidence": 1.0}
    option_values = answer_options if isinstance(answer_options, (list, tuple)) else [answer_options or ""]
    option_mentions = [f"OPTION:{chr(65 + index)}" for index, option in enumerate(option_values) if text_occurrence_count(str(option), raw)]
    if option_mentions:
        return {
            "leak_class": "answer_option_visible_elsewhere",
            "explaining_unit_ids": option_mentions,
            "confidence": 1.0,
            "exposure_origin": "answer_option",
        }
    if text_occurrence_count(instruction, raw):
        return {"leak_class": "instruction_contains_raw", "explaining_unit_ids": [], "confidence": 1.0}
    if text_occurrence_count(system_prompt, raw):
        return {"leak_class": "system_prompt_contains_raw", "explaining_unit_ids": [], "confidence": 1.0}
    emitted_text = str(record.get("emitted_text", ""))
    if record.get("origin") == "system_placeholder" and text_occurrence_count(emitted_text, raw):
        return {"leak_class": "placeholder_lexical_collision", "explaining_unit_ids": [], "confidence": 1.0}
    if raw.casefold() in generic_values:
        return {"leak_class": "generic_category_value_collision", "explaining_unit_ids": [], "confidence": 0.8}
    if record.get("overlap_component_id") and record.get("emission_status") != "local_hidden":
        return {"leak_class": "unresolved_overlap_leak", "explaining_unit_ids": [], "confidence": 0.7}
    return {"leak_class": "unknown", "explaining_unit_ids": [], "confidence": 0.0}
