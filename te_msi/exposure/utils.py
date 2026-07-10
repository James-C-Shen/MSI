"""Numerically safe Fast-TIE helpers."""

from __future__ import annotations

import math
import re
import string
from typing import Any


BOUNDARY_PUNCTUATION = string.punctuation + "，。！？；：、‘’“”（）【】《》"


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = low
    if not math.isfinite(number):
        number = low
    return max(low, min(high, number))


def normalize_text(value: str | None) -> str:
    text = re.sub(r"\s+", " ", str(value or "").lower().strip())
    return text.strip(BOUNDARY_PUNCTUATION).strip()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(default)
    if not math.isfinite(number):
        number = float(default)
    return clamp(number)


def noisy_or(values: list[float]) -> float:
    complement = 1.0
    for value in values:
        complement *= 1.0 - clamp(value)
    return clamp(1.0 - complement)


def geometric_mean(values: list[float], epsilon: float = 1e-8) -> float:
    if not values:
        return 0.0
    safe_values = [max(clamp(value), epsilon) for value in values]
    return clamp(math.exp(sum(math.log(value) for value in safe_values) / len(safe_values)))


def transform_metadata(allocated_unit: dict[str, Any]) -> dict[str, Any]:
    metadata = allocated_unit.get("metadata", {})
    if not isinstance(metadata, dict):
        return {}
    transform = metadata.get("transform", {})
    return transform if isinstance(transform, dict) else {}
