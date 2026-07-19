"""Shared risk-weighted TIE aggregation formulas."""

from __future__ import annotations

from typing import Any, Iterable

from te_msi.exposure.utils import clamp


def aggregate_risk_weighted_exposure(
    records: Iterable[Any],
    *,
    epsilon: float,
    risk_key: str = "privacy_risk",
    dependency_key: str = "task_dependency",
    exposure_key: str = "learnable_exposure",
) -> dict[str, float]:
    """Compute the paper's E_sens and E_avoid over mentions or entities."""

    values = [
        item.to_dict() if hasattr(item, "to_dict") else dict(item)
        for item in records
    ]
    risk_mass = sum(clamp(item.get(risk_key, 0.0) or 0.0) for item in values)
    avoidable_risk_mass = sum(
        clamp(item.get(risk_key, 0.0) or 0.0)
        * (1.0 - clamp(item.get(dependency_key, 0.0) or 0.0))
        for item in values
    )
    sensitive_numerator = sum(
        clamp(item.get(risk_key, 0.0) or 0.0)
        * clamp(item.get(exposure_key, 0.0) or 0.0)
        for item in values
    )
    avoidable_numerator = sum(
        clamp(item.get(risk_key, 0.0) or 0.0)
        * (1.0 - clamp(item.get(dependency_key, 0.0) or 0.0))
        * clamp(item.get(exposure_key, 0.0) or 0.0)
        for item in values
    )
    return {
        "sensitivity_risk_mass": risk_mass,
        "avoidable_risk_mass": avoidable_risk_mass,
        "sensitive_numerator": sensitive_numerator,
        "avoidable_numerator": avoidable_numerator,
        "sensitivity_weighted_exposure": (
            clamp(sensitive_numerator / risk_mass) if risk_mass > epsilon else 0.0
        ),
        "avoidable_exposure": (
            clamp(avoidable_numerator / avoidable_risk_mass)
            if avoidable_risk_mass > epsilon else 0.0
        ),
    }
