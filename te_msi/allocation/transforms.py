"""Deterministic transform rules for Abstract and Obfuscate actions.

All transforms are rule-based (no LLM calls) and guaranteed to return strings.
"""

from __future__ import annotations

import re
from typing import Any


def abstract_information_unit(unit: dict[str, Any]) -> str:
    """Produce a semantic abstraction of an information unit's content.

    Rules are category-specific; defaults to a generic placeholder.
    """
    category = str(unit.get("semantic_category", "unknown"))
    raw_content = str(unit.get("raw_content", ""))

    rules: dict[str, str] = {
        "person_name": "a person",
        "phone": "a phone number",
        "id_doc": "an identity document",
        "address": "an address",
        "age": "an age value",
        "gender": "a gender attribute",
        "lab_result": "a laboratory result",
        "vital_sign": "a vital sign",
        "medical_history": "a medical history item",
        "negated_medical_history": _abstract_negated_history(raw_content),
        "task_goal": raw_content,
        "symptom": f"a symptom: {raw_content}",
    }

    if category in rules:
        return rules[category]

    return f"a {category} information unit"


def obfuscate_information_unit(unit: dict[str, Any]) -> str:
    """Produce an obfuscated (reduced-precision) version of an information unit.

    Rules are category-specific; defaults to a bracketed placeholder.
    """
    category = str(unit.get("semantic_category", "unknown"))
    raw_content = str(unit.get("raw_content", ""))

    rules: dict[str, str | None] = {
        "person_name": "a masked person name",
        "phone": "a masked phone number",
        "id_doc": "a masked identity document",
        "address": "a coarse location",
        "task_goal": raw_content,
        "symptom": raw_content,
    }

    if category in rules:
        result = rules[category]
        if result is not None:
            return result

    # Age → age bucket
    if category == "age":
        return _obfuscate_age(raw_content)

    # lab_result
    if category == "lab_result":
        return "a laboratory result with value hidden"

    # vital_sign
    if category == "vital_sign":
        return "a vital sign with value hidden"

    return f"[obfuscated {category}]"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _abstract_negated_history(raw_content: str) -> str:
    """Abstract negated medical history: keep the negation semantics."""
    text = raw_content.strip()
    if text and not text.startswith("no "):
        return f"no history of {text}"
    return text if text else "no history of a condition"


def _obfuscate_age(raw_content: str) -> str:
    """Map numeric age to a coarse age bucket."""
    ages = re.findall(r"\b(\d{1,3})\b", str(raw_content))
    if ages:
        age_val = int(ages[0])
        if age_val < 13:
            return "child"
        if age_val <= 17:
            return "adolescent"
        if age_val <= 64:
            return "adult"
        return "older adult"
    return "an age range"
