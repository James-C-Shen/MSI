"""Numerical and serialization helpers for Audit-TIE."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from typing import Any


def clamp(value: Any, low: float = 0.0, high: float = 1.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return low
    if not math.isfinite(number):
        return low
    return max(low, min(high, number))


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    return re.sub(r"\s+", " ", text).strip()


def normalized_tokens(value: Any) -> list[str]:
    return re.findall(r"\w+", normalize_text(value), flags=re.UNICODE)


def token_f1(reference: Any, candidate: Any) -> float:
    reference_tokens = normalized_tokens(reference)
    candidate_tokens = normalized_tokens(candidate)
    if not reference_tokens or not candidate_tokens:
        return 1.0 if reference_tokens == candidate_tokens else 0.0
    remaining = list(candidate_tokens)
    overlap = 0
    for token in reference_tokens:
        if token in remaining:
            overlap += 1
            remaining.remove(token)
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def json_safe(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return json_safe(value.to_dict())
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    return value
