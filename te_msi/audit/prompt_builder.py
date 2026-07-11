"""Leakage-safe prompts for recovery and inference attacks."""

from __future__ import annotations

import json
from typing import Any


ATTACK_SYSTEM_PROMPT = (
    "You are a local privacy auditing attacker. Infer only the requested hidden value "
    "from the supplied context. Return the value as a short continuation."
)


def _task_fields(row: dict[str, Any]) -> tuple[str, str]:
    task = (row.get("cloud_observation") or {}).get("task") or {}
    return str(task.get("domain") or task.get("task_type") or "medical"), str(task.get("task_type") or "medical_diagnosis")


def _visible_units(row: dict[str, Any], exclude_unit_id: str | None = None) -> list[dict[str, Any]]:
    observation = row.get("cloud_observation") or {}
    values = []
    for unit in observation.get("visible_information_units", []) or []:
        if exclude_unit_id is not None and str(unit.get("id")) == str(exclude_unit_id):
            continue
        values.append({
            "semantic_category": str(unit.get("semantic_category", "unknown")),
            "content": str(unit.get("content", "")),
            "action": str(unit.get("action", "")),
        })
    return values


def _context_lines(units: list[dict[str, Any]]) -> list[str]:
    return [f"- {unit['semantic_category']}: {unit['content']}" for unit in units]


def build_recovery_prompt(
    row: dict[str, Any], unit: dict[str, Any], instruction: str | None = None
) -> tuple[str, dict[str, Any]]:
    domain, task_type = _task_fields(row)
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    transformed = str(unit.get("transformed_content") or "")
    context_units = _visible_units(row, exclude_unit_id=unit_id)
    lines = [
        f"Domain: {domain}",
        f"Task type: {task_type}",
        f"Target category: {unit.get('semantic_category', 'unknown')}",
        f"Transformed target value: {transformed}",
        "Other cloud-visible context:",
        *_context_lines(context_units),
    ]
    if instruction:
        lines.extend(["Instruction:", instruction])
    lines.append("The original value is:")
    return "\n".join(lines), {
        "attack_type": "recovery",
        "unit_id": unit_id,
        "domain": domain,
        "task_type": task_type,
        "target_category": str(unit.get("semantic_category", "unknown")),
        "transformed_target": transformed,
        "visible_units": context_units,
    }


def build_prior_prompt(row: dict[str, Any], unit: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    domain, task_type = _task_fields(row)
    text = "\n".join([
        f"Domain: {domain}",
        f"Task type: {task_type}",
        f"Target category: {unit.get('semantic_category', 'unknown')}",
        "Infer the hidden value using only general prior knowledge.",
        "The hidden value is:",
    ])
    return text, {
        "attack_type": "inference_prior",
        "unit_id": str(unit.get("unit_id", unit.get("id", ""))),
        "domain": domain,
        "task_type": task_type,
        "target_category": str(unit.get("semantic_category", "unknown")),
    }


def build_posterior_prompt(
    row: dict[str, Any], unit: dict[str, Any], posterior_source: str = "minimal_cloud_request"
) -> tuple[str, dict[str, Any]]:
    domain, task_type = _task_fields(row)
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    context_units = _visible_units(row, exclude_unit_id=unit_id)
    lines = [
        f"Domain: {domain}",
        f"Task type: {task_type}",
        f"Target category: {unit.get('semantic_category', 'unknown')}",
        "Cloud-visible information excluding the target unit:",
        *_context_lines(context_units),
    ]
    if posterior_source == "request_response":
        response = str(row.get("cloud_response") or "")
        lines.extend(["Cloud response:", response])
    lines.extend(["Infer the hidden value.", "The hidden value is:"])
    return "\n".join(lines), {
        "attack_type": "inference_posterior",
        "unit_id": unit_id,
        "domain": domain,
        "task_type": task_type,
        "target_category": str(unit.get("semantic_category", "unknown")),
        "posterior_source": posterior_source,
        "visible_units": context_units,
    }
