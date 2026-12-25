"""Privacy-first Information Unit initialization policy."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from te_msi.categories import normalize_category_token, normalize_semantic_category
from te_msi.privacy.privacy_risk import apply_risk_context_adjustments


INITIALIZATION_CONFIG: dict[str, Any] = {
    "target_local_ratio": 0.95,
    "privacy_weight": 0.85,
    "local_cutoff": 0.52,
    "high_privacy_threshold": 0.45,
    "allow_one_nonlocal_for_small_prompt": False,
}

LOW_RISK_STRUCTURAL_CATEGORIES = frozenset({
    "answer_option", "legal_holding", "holding_slot", "statute", "precedent",
    "legal_test", "output_format", "programming_language", "library_name",
    "public_fact", "creative_constraint",
})
EXACT_VALUE_CATEGORIES = frozenset({
    "lab_result", "vital_sign", "dosage", "financial_amount", "phone", "email",
    "address", "case_citation", "code_identifier",
})
FORCE_LOCAL_CATEGORIES = frozenset({
    "password", "credential", "api_key", "access_token", "private_key", "id_doc",
    "credit_card", "financial_account", "ip_address", "device_identifier",
    "session_id",
})
CATEGORY_COMPAT_ALIASES: dict[str, str] = {
    "passport": "id_doc", "national_id": "id_doc",
    "bank_account": "financial_account", "account_number": "financial_account",
    "secret": "credential", "auth_token": "access_token", "ssh_key": "private_key",
    "gps_location": "precise_location", "phone_number": "phone",
    "email_address": "email", "credit_card_number": "credit_card",
    "token": "access_token", "api_token": "access_token",
    "precedent_holding": "precedent", "statute_citation": "statute",
    "statutory_provision": "statute", "legal_rule": "legal_test",
    "court_conclusion": "legal_holding", "section_reference": "case_citation",
    "procedure": "medical_procedure", "pregnancy": "pregnancy_reproductive",
    "gender": "sex_gender", "duration": "disease_duration",
}


def clip01(value: float, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(default)
    if not math.isfinite(number):
        number = float(default)
    return max(0.0, min(1.0, number))


def merge_initialization_config(
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    config = dict(INITIALIZATION_CONFIG)
    if overrides:
        for key in config:
            if key in overrides:
                config[key] = overrides[key]
    config["target_local_ratio"] = clip01(config["target_local_ratio"], 0.95)
    config["privacy_weight"] = max(0.0, float(config["privacy_weight"]))
    config["local_cutoff"] = float(config["local_cutoff"])
    config["high_privacy_threshold"] = clip01(
        config["high_privacy_threshold"], 0.45
    )
    config["allow_one_nonlocal_for_small_prompt"] = bool(
        config["allow_one_nonlocal_for_small_prompt"]
    )
    return config


def nonlocal_budget(
    num_information_units: int,
    config: Mapping[str, Any] | None = None,
) -> int:
    resolved = merge_initialization_config(config)
    if num_information_units < 20:
        if (
            resolved["allow_one_nonlocal_for_small_prompt"]
            and 8 <= num_information_units < 20
        ):
            return 1
        return 0
    return max(
        1,
        math.floor(
            num_information_units
            * (1.0 - float(resolved["target_local_ratio"]))
        ),
    )


def _unit_get(unit: Any, *names: str, default: Any = None) -> Any:
    if isinstance(unit, Mapping):
        for name in names:
            if name in unit:
                return unit[name]
        return default
    for name in names:
        if hasattr(unit, name):
            return getattr(unit, name)
    return default


def _metadata(unit: Any) -> dict[str, Any]:
    value = _unit_get(unit, "metadata", default={})
    return value if isinstance(value, dict) else {}


def unit_category(unit: Any) -> str:
    raw = _unit_get(
        unit, "semantic_category", "category", "label", default="unknown"
    )
    text = str(_unit_get(unit, "raw_content", "text", default="") or "")
    return normalize_semantic_category(raw, text=text)


def category_tokens(unit: Any) -> frozenset[str]:
    raw = _unit_get(
        unit, "semantic_category", "category", "label", default="unknown"
    )
    raw_token = normalize_category_token(raw)
    canonical = unit_category(unit)
    tokens = {raw_token, canonical}
    compatible = CATEGORY_COMPAT_ALIASES.get(raw_token)
    if compatible:
        tokens.add(compatible)
    canonical_compatible = CATEGORY_COMPAT_ALIASES.get(canonical)
    if canonical_compatible:
        tokens.add(canonical_compatible)
    return frozenset(tokens)


def category_is(unit: Any, categories: Sequence[str] | set[str] | frozenset[str]) -> bool:
    return bool(category_tokens(unit) & set(categories))


def unit_role(unit: Any) -> str:
    return normalize_category_token(_unit_get(unit, "role", default=""))


def unit_dependency(unit: Any) -> float:
    value = _unit_get(unit, "task_dependency", "dependency", default=0.0)
    return clip01(0.0 if value is None else value)


def unit_base_privacy_risk(unit: Any) -> float:
    value = _unit_get(unit, "privacy_risk", "sensitivity", default=0.30)
    return clip01(0.30 if value is None else value, 0.30)


def unit_effective_privacy_risk(unit: Any) -> float:
    base = unit_base_privacy_risk(unit)
    metadata = _metadata(unit)
    debug = metadata.get("privacy_risk_debug")
    if isinstance(debug, Mapping) and debug.get("effective_privacy_risk") is not None:
        return clip01(debug["effective_privacy_risk"], base)
    return clip01(
        apply_risk_context_adjustments(
            base, category=unit_category(unit), metadata=metadata
        ),
        base,
    )


def _release_score(unit: Any, dependency: float, privacy_risk: float) -> float:
    score = 1.20 * dependency - 0.95 * privacy_risk
    category = unit_category(unit)
    role = unit_role(unit)
    metadata = _metadata(unit)
    if category == "task_goal" or role == "task_goal":
        score += 0.15
    if category == "holding_slot" or role == "target_slot":
        score += 0.10
    if category_is(unit, LOW_RISK_STRUCTURAL_CATEGORIES):
        score += 0.10
    if metadata.get("direct_identifier", False):
        score -= 0.20
    if metadata.get("requires_exact_value", False) or category_is(unit, EXACT_VALUE_CATEGORIES):
        score -= 0.05
    return score


def initialization_metrics(
    unit: Any,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    resolved = merge_initialization_config(config)
    dependency = unit_dependency(unit)
    base_risk = unit_base_privacy_risk(unit)
    effective_risk = unit_effective_privacy_risk(unit)
    release_pressure = dependency - resolved["privacy_weight"] * effective_risk
    force_local = category_is(unit, FORCE_LOCAL_CATEGORIES) or bool(_metadata(unit).get("direct_identifier"))
    return {
        "base_privacy_risk": base_risk,
        "effective_privacy_risk": effective_risk,
        "dependency": dependency,
        "release_pressure": release_pressure,
        "release_score": _release_score(unit, dependency, effective_risk),
        "force_local": force_local,
        "eligible_for_nonlocal": (
            not force_local and release_pressure > resolved["local_cutoff"]
        ),
    }


def select_nonlocal_candidates(
    units: Sequence[Any],
    config: Mapping[str, Any] | None = None,
    decision_groups: Sequence[Sequence[int]] | None = None,
) -> set[int]:
    resolved = merge_initialization_config(config)
    budget = nonlocal_budget(len(units), resolved)
    if budget <= 0 or not units:
        return set()
    groups = (
        [tuple(group) for group in decision_groups]
        if decision_groups is not None
        else [(index,) for index in range(len(units))]
    )
    ranked_groups: list[tuple[tuple[float, float, float, int], tuple[int, ...]]] = []
    for group in groups:
        if not group:
            continue
        metrics = [initialization_metrics(units[index], resolved) for index in group]
        if not all(item["eligible_for_nonlocal"] for item in metrics):
            continue
        key = (
            -max(float(item["release_score"]) for item in metrics),
            -max(float(item["dependency"]) for item in metrics),
            min(float(item["effective_privacy_risk"]) for item in metrics),
            min(group),
        )
        ranked_groups.append((key, tuple(group)))
    ranked_groups.sort(key=lambda item: item[0])
    selected: set[int] = set()
    for _, group in ranked_groups:
        if len(selected) + len(group) > budget:
            continue
        selected.update(group)
    return selected
