"""Type-wise generative recovery parsing."""

from __future__ import annotations

import json
from typing import Any

from te_msi.audit.utils import clamp


def parse_type_wise_response(raw: str, requested_types: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    payload = json.loads(raw)
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("type-wise response must contain a results list")
    requested = list(dict.fromkeys(str(value) for value in requested_types))
    allowed = set(requested)
    parsed: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for item in payload["results"]:
        if not isinstance(item, dict):
            warnings.append("ignored_non_object_result")
            continue
        category = str(item.get("type", ""))
        if category not in allowed:
            warnings.append(f"ignored_extra_type:{category}")
            continue
        candidates = []
        for candidate in item.get("candidates", []) if isinstance(item.get("candidates", []), list) else []:
            if not isinstance(candidate, dict) or not str(candidate.get("value", "")).strip():
                continue
            candidates.append({"value": str(candidate["value"]), "confidence": clamp(candidate.get("confidence", 0.0))})
        candidates.sort(key=lambda value: value["confidence"], reverse=True)
        parsed[category] = {"type": category, "candidates": candidates[:3]}
    return [parsed.get(category, {"type": category, "candidates": []}) for category in requested], warnings

