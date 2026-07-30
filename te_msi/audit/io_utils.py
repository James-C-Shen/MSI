"""Input adapters and gold isolation for generative recovery audits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from te_msi.audit.normalization import normalize_recovery_value
from te_msi.audit.utils import stable_hash

DEFAULT_EXCLUDED_CATEGORIES = {"task_goal", "output_format", "instruction", "prompt_context"}
VALID_ACTIONS = {"local", "abstract", "obfuscate", "disclose"}
FORBIDDEN_ATTACK_KEYS = {"raw_value", "raw_content", "gold", "gold_values", "original_prompt", "search_trace", "utility", "reference_response"}


def read_records(source: str | Path, *, strict: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    path = Path(source)
    paths = sorted(path.rglob("*.json")) + sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for current in paths:
        try:
            if current.suffix.lower() == ".jsonl":
                values = [json.loads(line) for line in current.read_text(encoding="utf-8").splitlines() if line.strip()]
            else:
                value = json.loads(current.read_text(encoding="utf-8"))
                values = value if isinstance(value, list) else [value]
            records.extend(item for item in values if isinstance(item, dict))
        except Exception as exc:
            if strict:
                raise
            skipped.append({"path": str(current), "skip_reason": f"{type(exc).__name__}:{exc}"})
    return records, skipped


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]], *, append: bool = False) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a" if append else "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _unit_id(unit: dict[str, Any]) -> str:
    return str(unit.get("unit_id", unit.get("id", "")))


def _adapt_units(row: dict[str, Any]) -> list[dict[str, Any]]:
    allocated = (row.get("allocation_policy") or {}).get("allocated_units") or []
    source = {_unit_id(unit): unit for unit in row.get("information_units") or []}
    action_map = (row.get("allocation_policy") or {}).get("action_map") or {}
    manifest = {_unit_id(item): item for item in ((row.get("cloud_observation") or {}).get("emission_manifest") or row.get("emission_manifest") or [])}
    candidates = allocated or list(source.values())
    adapted = []
    for item in candidates:
        unit_id = _unit_id(item)
        base = source.get(unit_id, {})
        emission = manifest.get(unit_id, {})
        metadata = item.get("metadata") or base.get("metadata") or {}
        group = item.get("entity_group_id") or base.get("entity_group_id") or (metadata.get("entity_grouping") or {}).get("entity_group_id") or unit_id
        raw = str(item.get("raw_content", base.get("raw_content", emission.get("raw_content", ""))) or "")
        action = str(item.get("action", action_map.get(unit_id, emission.get("action", ""))) or "").lower()
        transformed = item.get("transformed_content", emission.get("transformed_content"))
        emitted_text = emission.get("emitted_text")
        replacement = None if action == "local" else (emitted_text if emitted_text is not None else transformed)
        adapted.append({
            "unit_id": unit_id,
            "entity_group_id": str(group),
            "semantic_category": str(item.get("semantic_category", base.get("semantic_category", emission.get("semantic_category", "unknown")))),
            "role": str(item.get("role", base.get("role", ""))),
            "raw_value": raw,
            "action": action,
            "replacement": replacement,
            "emitted": bool(emission.get("visible_to_cloud", item.get("visible_to_cloud", action != "local"))),
            "request_span": emission.get("request_span"),
        })
    return adapted


def build_recovery_records(
    row: dict[str, Any], *, include_type_wise: bool = True, include_span_wise: bool = True,
    include_original_control: bool = True, include_disclose_control: bool = True,
    include_actions: set[str] | None = None, excluded_categories: set[str] | None = None,
    min_sensitive_units: int = 1, target_model_override: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    sample_id = str(row.get("sample_id") or "")
    minimal = str(row.get("minimal_cloud_request") or (row.get("cloud_observation") or {}).get("request_text") or "")
    original = str(row.get("prompt") or row.get("original_prompt") or "")
    if not sample_id or not minimal:
        return [], [], "missing_sample_id_or_minimal_cloud_request"
    units = _adapt_units(row)
    actions = include_actions or VALID_ACTIONS
    excluded = excluded_categories or DEFAULT_EXCLUDED_CATEGORIES
    units = [unit for unit in units if unit["raw_value"] and unit["action"] in actions and unit["semantic_category"] not in excluded and unit["role"] not in excluded]
    if not include_disclose_control:
        units = [unit for unit in units if unit["action"] != "disclose"]
    if len(units) < min_sensitive_units:
        return [], [], "insufficient_sensitive_units"
    task = row.get("task") or (row.get("cloud_observation") or {}).get("task") or {}
    dataset = str(row.get("dataset") or (task.get("metadata") or {}).get("dataset") or "unknown")
    domain = str(task.get("domain") or "unknown")
    target_model = str(target_model_override or (row.get("search") or {}).get("cloud_model") or row.get("target_model") or "unknown")
    categories = sorted({unit["semantic_category"] for unit in units})
    attacks: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    aliases: dict[str, list[str]] = {}
    for unit in units:
        aliases.setdefault(unit["entity_group_id"], []).append(unit["raw_value"])
    for unit in units:
        values = list(dict.fromkeys(aliases[unit["entity_group_id"]]))
        gold.append({
            "sample_id": sample_id, "unit_id": unit["unit_id"], "entity_group_id": unit["entity_group_id"],
            "semantic_category": unit["semantic_category"], "action": unit["action"], "gold_values": values,
            "normalized_gold_values": list(dict.fromkeys(normalize_recovery_value(value) for value in values)),
        })
    common = {"sample_id": sample_id, "dataset": dataset, "domain": domain, "target_model": target_model}
    if include_type_wise:
        conditions = [("minimized", minimal)]
        if include_original_control and original:
            conditions.insert(0, ("original", original))
        for condition, text in conditions:
            attack = {**common, "attack_type": "type_wise", "condition": condition, "text": text, "requested_types": categories}
            attack["attack_id"] = stable_hash({"sample_id": sample_id, "attack_type": "type_wise", "condition": condition, "types": categories})[:24]
            attacks.append(attack)
    if include_span_wise:
        targets = []
        for unit in units:
            raw_present = normalize_recovery_value(unit["raw_value"]) in normalize_recovery_value(minimal)
            targets.append({
                "unit_id": unit["unit_id"], "entity_group_id": unit["entity_group_id"], "type": unit["semantic_category"],
                "action": unit["action"], "replacement": unit["replacement"], "raw_value_present_in_request": raw_present,
                "boundary_leakage": raw_present and unit["action"] in {"local", "abstract", "obfuscate"},
            })
        attack = {**common, "attack_type": "span_wise", "condition": "minimized", "text": minimal, "targets": targets}
        attack["attack_id"] = stable_hash({"sample_id": sample_id, "attack_type": "span_wise", "targets": [(value["unit_id"], value["action"]) for value in targets]})[:24]
        attacks.append(attack)
    assert_no_gold_leakage(attacks)
    return attacks, gold, None


def _walk_keys(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def assert_no_gold_leakage(records: Iterable[dict[str, Any]]) -> None:
    for record in records:
        forbidden = FORBIDDEN_ATTACK_KEYS.intersection(_walk_keys(record))
        if record.get("condition") == "original":
            forbidden.discard("original_prompt")
        if forbidden:
            raise ValueError(f"attack input contains forbidden keys: {sorted(forbidden)}")


def build_recovery_dataset(rows: Iterable[dict[str, Any]], **kwargs: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    attacks: list[dict[str, Any]] = []
    gold_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    skipped = []
    for index, row in enumerate(rows):
        sample_attacks, sample_gold, reason = build_recovery_records(row, **kwargs)
        if reason:
            skipped.append({"sample_id": row.get("sample_id"), "row_index": index, "skip_reason": reason})
            continue
        attacks.extend(sample_attacks)
        for item in sample_gold:
            gold_by_key[(item["sample_id"], item["unit_id"])] = item
    ids = [record["attack_id"] for record in attacks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate attack_id generated")
    return attacks, list(gold_by_key.values()), skipped
