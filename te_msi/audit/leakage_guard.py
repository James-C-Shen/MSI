"""Strict target leakage checks for attack contexts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from te_msi.audit.utils import normalize_text


FORBIDDEN_KEYS = {
    "raw_content", "source_unit", "original_prompt", "gold_target", "restore_mapping",
    "original_span", "target_value", "target_candidate_list", "synthetic_target_metadata",
}


@dataclass
class LeakageReport:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    checked_fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "reasons": list(self.reasons), "checked_fields": list(self.checked_fields)}


def _walk(value: Any, path: str = ""):
    if isinstance(value, dict):
        for key, item in value.items():
            current = f"{path}.{key}" if path else str(key)
            yield current, key, item
            yield from _walk(item, current)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, f"{path}[{index}]")


def _is_short_word(value: str) -> bool:
    return len(re.findall(r"\w+", value)) == 1 and len(value) <= 3


def check_attack_context(
    target_value: str,
    context_text: str,
    context_payload: Any = None,
    strict: bool = True,
) -> LeakageReport:
    target = normalize_text(target_value)
    context = normalize_text(context_text)
    reasons: list[str] = []
    checked: list[str] = ["context_text"]
    if target:
        if _is_short_word(target):
            if re.search(rf"(?<!\w){re.escape(target)}(?!\w)", context):
                reasons.append("target_value_found_in_context_text")
        elif target in context:
            reasons.append("target_value_found_in_context_text")
    for path, key, value in _walk(context_payload):
        checked.append(path)
        key_normalized = str(key).lower()
        if key_normalized in FORBIDDEN_KEYS:
            reasons.append(f"forbidden_context_key:{path}")
        if isinstance(value, (str, int, float)) and target:
            text = normalize_text(value)
            if text == target or (not _is_short_word(target) and target in text):
                reasons.append(f"target_value_found_in_payload:{path}")
    reasons = list(dict.fromkeys(reasons))
    report = LeakageReport(passed=not reasons, reasons=reasons, checked_fields=checked)
    if strict and not report.passed:
        raise ValueError("Attack target leakage guard failed: " + "; ".join(reasons))
    return report
