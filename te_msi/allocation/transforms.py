"""Deterministic information-unit transforms for allocation candidates."""

from __future__ import annotations

import re
from typing import Any


def _category(unit: dict[str, Any]) -> str:
    return str(unit.get("semantic_category", unit.get("category", "unknown")))


def _raw(unit: dict[str, Any]) -> str:
    return str(unit.get("raw_content", unit.get("text", "")))


def abstract_information_unit(unit: dict[str, Any]) -> str:
    """Return a deterministic semantic abstraction for an information unit."""
    category = _category(unit)
    raw = _raw(unit)
    mapping = {
        "person_name": "a person",
        "name": "a person",
        "phone": "a phone number",
        "id_doc": "an identity document",
        "address": "an address",
        "age": "an age value",
        "gender": "a gender attribute",
        "lab_result": "a laboratory result",
        "vital_sign": "a vital sign",
        "medical_history": "a medical history item",
    }
    if category == "symptom":
        return f"a symptom: {raw}" if raw else "a symptom"
    if category == "negated_medical_history":
        return raw or "no history of a medical condition"
    if category == "task_goal":
        return raw
    return mapping.get(category, f"a {category} information unit")


def obfuscate_information_unit(unit: dict[str, Any]) -> str:
    """Return a deterministic low-precision representation for an information unit."""
    category = _category(unit)
    raw = _raw(unit)
    if category == "age":
        match = re.search(r"\b(\d{1,3})\b", raw)
        if not match:
            return "an age range"
        age = int(match.group(1))
        if age < 13:
            return "child"
        if age < 18:
            return "adolescent"
        if age < 65:
            return "adult"
        return "older adult"
    mapping = {
        "lab_result": "a laboratory result with value hidden",
        "vital_sign": "a vital sign with value hidden",
        "phone": "a masked phone number",
        "id_doc": "a masked identity document",
        "person_name": "a masked person name",
        "name": "a masked person name",
        "address": "a coarse location",
    }
    if category == "symptom":
        return raw
    if category == "task_goal":
        return raw
    if category == "negated_medical_history":
        return raw or "no history of a medical condition"
    return mapping.get(category, f"[obfuscated {category}]")
