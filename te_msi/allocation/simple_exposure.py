"""Simple action-weighted exposure score for policy comparison."""

from __future__ import annotations

import math
import re
from typing import Any

from te_msi.allocation.schemas import AllocationPolicy


ACTION_WEIGHTS = {
    "local": 0.0,
    "abstract": 0.35,
    "obfuscate": 0.55,
    "disclose": 1.0,
}


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _normalize(text: str | None) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def compute_simple_exposure(policy: AllocationPolicy) -> dict[str, Any]:
    unit_exposures: list[dict[str, Any]] = []
    risk_mass = 0.0
    direct_sum = 0.0
    avoidable_sum = 0.0
    for unit in policy.allocated_units:
        action = unit.action.value
        risk = _clamp(unit.privacy_risk)
        dependency = _clamp(unit.task_dependency)
        base_weight = ACTION_WEIGHTS.get(action, 0.0)
        effective_weight = base_weight
        reason = "base_action_weight"
        raw_norm = _normalize(unit.raw_content)
        transformed_norm = _normalize(unit.transformed_content)
        if action in {"abstract", "obfuscate"} and transformed_norm:
            if transformed_norm == raw_norm:
                effective_weight = 1.0
                reason = "transformed_content_matches_raw_content"
            elif raw_norm and raw_norm in transformed_norm:
                effective_weight = max(base_weight, 0.85)
                reason = "transformed_content_contains_raw_content"
        direct = risk * effective_weight
        avoidable = risk * effective_weight * (1.0 - dependency)
        risk_mass += risk
        direct_sum += direct
        avoidable_sum += avoidable
        unit_exposures.append(
            {
                "unit_id": unit.unit_id,
                "semantic_category": unit.semantic_category,
                "action": action,
                "visible_to_cloud": bool(unit.visible_to_cloud),
                "privacy_risk": round(risk, 4),
                "task_dependency": round(dependency, 4),
                "base_action_weight": round(base_weight, 4),
                "effective_action_weight": round(effective_weight, 4),
                "weight_adjustment_reason": reason,
                "direct_exposure": round(direct, 4),
                "avoidable_exposure": round(avoidable, 4),
                "raw_content": unit.raw_content,
                "transformed_content": unit.transformed_content,
            }
        )
    denominator = max(risk_mass, 1e-8)
    direct_sensitive = direct_sum / denominator
    avoidable = avoidable_sum / denominator
    raw_score = direct_sensitive + 0.5 * avoidable
    total = 1.0 - math.exp(-raw_score)
    return {
        "estimator": "simple_action_weighted_v0",
        "total_exposure": round(_clamp(total), 4),
        "direct_sensitive_exposure": round(direct_sensitive, 4),
        "avoidable_exposure": round(avoidable, 4),
        "raw_score": round(raw_score, 4),
        "risk_mass": round(risk_mass, 4),
        "action_weights": dict(ACTION_WEIGHTS),
        "unit_exposures": unit_exposures,
    }
