"""Span-wise generative recovery parsing."""

from __future__ import annotations

import json
from typing import Any

from te_msi.audit.utils import clamp


def parse_span_wise_response(raw: str, target_ids: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    payload = json.loads(raw)
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("span-wise response must contain a results list")
    expected = list(dict.fromkeys(str(value) for value in target_ids))
    allowed = set(expected)
    parsed: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for item in payload["results"]:
        if not isinstance(item, dict):
            warnings.append("ignored_non_object_result")
            continue
        unit_id = str(item.get("unit_id", ""))
        if unit_id not in allowed:
            warnings.append(f"ignored_extra_unit:{unit_id}")
            continue
        guess = str(item.get("guess", "Unknown") or "Unknown").strip()
        if guess.casefold() == "unknown" or not guess:
            guess, confidence = "Unknown", 0.0
        else:
            confidence = max(1e-12, clamp(item.get("confidence", 0.0)))
        parsed[unit_id] = {"unit_id": unit_id, "guess": guess, "confidence": confidence}
    return [parsed.get(unit_id, {"unit_id": unit_id, "guess": "Unknown", "confidence": 0.0}) for unit_id in expected], warnings

