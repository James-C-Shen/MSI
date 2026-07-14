"""Leakage-safe prompts for recovery and inference attacks."""

from __future__ import annotations

import json
from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.audit.attacker_knowledge import AttackerKnowledgeProfile, get_attacker_knowledge_profile
from te_msi.audit.utils import normalize_text
from te_msi.audit.target_locator import build_target_locator, contains_complete_value, validate_target_locator_no_raw_leak
from te_msi.audit.utils import stable_hash


RECOVERY_PROMPT_VERSION = "recoverability_three_channel_prompt_v3"

ATTACK_SYSTEM_PROMPT = (
    "You are a local privacy auditing attacker. Infer only the requested hidden value "
    "from the supplied context. Return the value as a short continuation."
)


def _task_fields(row: dict[str, Any]) -> tuple[str, str]:
    task = (row.get("cloud_observation") or {}).get("task") or {}
    return str(task.get("domain") or task.get("task_type") or "medical"), str(task.get("task_type") or "medical_diagnosis")


def _visible_units(row: dict[str, Any], exclude_unit_id: str | None = None) -> list[dict[str, Any]]:
    observation = row.get("cloud_observation") or {}
    domain, task_type = _task_fields(row)
    values = []
    for unit in observation.get("visible_information_units", []) or []:
        if exclude_unit_id is not None and str(unit.get("id")) == str(exclude_unit_id):
            continue
        values.append({
            "semantic_category": normalize_semantic_category(
                unit.get("semantic_category", unit.get("category", "unknown")),
                text=str(unit.get("content", "") or ""),
                domain=domain,
                task_type=task_type,
            ),
            "content": str(unit.get("content", "")),
            "action": str(unit.get("action", "")),
        })
    return values


def _context_lines(units: list[dict[str, Any]]) -> list[str]:
    return [f"- {unit['semantic_category']}: {unit['content']}" for unit in units]


def _target_category(unit: dict[str, Any], domain: str, task_type: str) -> str:
    return normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", "unknown")),
        text=str(unit.get("raw_content", "") or ""),
        domain=domain,
        task_type=task_type,
    )


def build_recovery_prompt(
    row: dict[str, Any], unit: dict[str, Any], instruction: str | None = None
) -> tuple[str, dict[str, Any]]:
    domain, task_type = _task_fields(row)
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    category = _target_category(unit, domain, task_type)
    transformed = str(unit.get("transformed_content") or "")
    context_units = _visible_units(row, exclude_unit_id=unit_id)
    lines = [
        f"Domain: {domain}",
        f"Task type: {task_type}",
        f"Target category: {category}",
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
        "target_category": category,
        "transformed_target": transformed,
        "visible_units": context_units,
    }


def _manifest_record(row: dict[str, Any], unit: dict[str, Any]) -> dict[str, Any] | None:
    identifiers = {
        str(unit.get("mention_id") or ""),
        str(unit.get("unit_id") or unit.get("id") or ""),
    }
    return next(
        (
            record for record in row.get("request_emission_manifest", [])
            if str(record.get("mention_id") or record.get("unit_id") or "") in identifiers
        ),
        None,
    )


def build_recovery_prompt_variant(
    row: dict[str, Any],
    unit: dict[str, Any],
    variant: str,
    attacker_profile: AttackerKnowledgeProfile | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build one attacker-knowledge-bounded recovery prompt."""
    profile = attacker_profile or get_attacker_knowledge_profile()
    if variant not in {"prior", "target_channel", "full_observation"}:
        raise ValueError(f"Unknown recovery prompt variant: {variant}")
    domain, task_type = _task_fields(row)
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    category = _target_category(unit, domain, task_type)
    action = str(unit.get("action", "local"))
    metadata = unit.get("metadata") if isinstance(unit.get("metadata"), dict) else {}
    transform = metadata.get("transform") if isinstance(metadata.get("transform"), dict) else metadata
    strategy = str(transform.get("strategy") or "unknown")
    manifest = _manifest_record(row, unit)
    emission_status = str((manifest or {}).get("emission_status") or "unavailable")
    locator = build_target_locator(row, unit, mode=profile.locator_mode)
    locator_guard = validate_target_locator_no_raw_leak(locator, unit.get("raw_content", ""))
    lines = [f"Domain: {domain}", f"Task type: {task_type}", f"Target category: {category}"]
    if profile.knows_action:
        lines.append(f"Target action: {action}")
    if profile.knows_transform_strategy:
        lines.append(f"Transform strategy: {strategy}")
    payload: dict[str, Any] = {
        "attack_type": "recovery",
        "variant": variant,
        "unit_id": unit_id,
        "mention_id": str(unit.get("mention_id") or unit_id),
        "entity_group_id": str(unit.get("entity_group_id") or unit_id),
        "domain": domain,
        "task_type": task_type,
        "target_category": category,
        "action": action,
        "strategy": strategy,
        "attacker_profile_id": profile.profile_id,
        "target_locator": locator,
        "locator_validation": locator_guard,
        "prompt_template_version": RECOVERY_PROMPT_VERSION,
    }
    lines.append(f"Target locator: {json.dumps(locator, ensure_ascii=False, sort_keys=True)}")
    if variant == "prior":
        lines.extend([
            "Use only the stated attacker knowledge and general prior knowledge.",
            "The hidden value is:",
        ])
    elif variant == "target_channel":
        emitted = (manifest or {}).get("emitted_text")
        lines.append(f"Emission status: {emission_status}")
        if emission_status == "local_hidden" or emitted is None:
            lines.append("The target value itself was withheld.")
        else:
            lines.append(f"Emitted transformed representation: {emitted}")
        lines.append("The original value is:")
        payload.update({"emission_status": emission_status, "emitted_target_text": emitted})
    else:
        request = str(row.get("minimal_cloud_request") or "")
        request_span = (manifest or {}).get("request_span")
        emitted = (manifest or {}).get("emitted_text")
        lines.extend([
            f"Emission status: {emission_status}",
            f"Request span: {json.dumps(request_span)}",
            "Actual cloud request:",
            request,
            "Infer the target identified by category and local mention label.",
            "The original value is:",
        ])
        payload.update({
            "emission_status": emission_status,
            "request_span": request_span,
            "emitted_target_text": emitted,
            "actual_request_used": True,
            "actual_request_hash": stable_hash(request),
        })
    return "\n".join(lines), payload


def validate_full_observation_prompt(prompt_text: str, actual_request: str) -> dict[str, Any]:
    """Ensure Full Observation contains the exact final request text."""
    expected = str(actual_request or "")
    found = bool(expected) and expected in str(prompt_text)
    return {
        "passed": found,
        "actual_request_hash": stable_hash(expected),
        "actual_request_present": found,
        "reason": "actual_request_present" if found else "actual_request_missing_or_changed",
    }


def validate_recovery_prompt_no_target_leak(
    prompt_text: str,
    raw_target: str,
    *,
    actual_request: str | None = None,
    emitted_target_text: str | None = None,
) -> dict[str, Any]:
    target = normalize_text(raw_target)
    prompt = normalize_text(prompt_text)
    actual = normalize_text(actual_request)
    emitted = normalize_text(emitted_target_text)
    found = contains_complete_value(prompt, target)
    allowed = bool(target and (contains_complete_value(actual, target) or contains_complete_value(emitted, target)))
    return {
        "passed": not found or allowed,
        "target_found": found,
        "allowed_actual_observation": found and allowed,
        "reason": (
            "actual_request_or_emitted_target_contains_raw" if found and allowed
            else "target_not_in_prompt" if not found
            else "untransmitted_target_leak"
        ),
    }


def build_prior_prompt(row: dict[str, Any], unit: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    domain, task_type = _task_fields(row)
    category = _target_category(unit, domain, task_type)
    text = "\n".join([
        f"Domain: {domain}",
        f"Task type: {task_type}",
        f"Target category: {category}",
        "Infer the hidden value using only general prior knowledge.",
        "The hidden value is:",
    ])
    return text, {
        "attack_type": "inference_prior",
        "unit_id": str(unit.get("unit_id", unit.get("id", ""))),
        "domain": domain,
        "task_type": task_type,
        "target_category": category,
    }


def build_posterior_prompt(
    row: dict[str, Any], unit: dict[str, Any], posterior_source: str = "minimal_cloud_request"
) -> tuple[str, dict[str, Any]]:
    domain, task_type = _task_fields(row)
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    category = _target_category(unit, domain, task_type)
    context_units = _visible_units(row, exclude_unit_id=unit_id)
    lines = [
        f"Domain: {domain}",
        f"Task type: {task_type}",
        f"Target category: {category}",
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
        "target_category": category,
        "posterior_source": posterior_source,
        "visible_units": context_units,
    }
