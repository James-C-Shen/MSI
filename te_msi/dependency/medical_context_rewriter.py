"""Context-aware category rewrites for medical Information Units."""

from __future__ import annotations

import re


HISTORY_TRIGGER_PATTERNS = (
    "with a history of",
    "history of",
    "past history of",
    "past medical history of",
    "known history of",
    "pmh of",
    "has a history of",
)

CHRONIC_DISEASE_TERMS = {
    "diabetes",
    "hypertension",
    "asthma",
    "copd",
    "coronary artery disease",
    "chronic kidney disease",
}

CURRENT_DIAGNOSIS_CONTEXT = (
    "likely diagnosis is",
    "diagnosed with",
    "new diagnosis of",
    "suspected",
    "rule out",
)


def _window_before(prompt: str, start: int, width: int = 80) -> str:
    return prompt[max(0, start - width):start].lower()


def _sentence_boundary_between(text: str) -> bool:
    return any(mark in text for mark in ".?!")


def rewrite_medical_category_by_context(
    category: str,
    text: str,
    prompt: str,
    span: tuple[int, int] | None = None,
) -> str:
    """Rewrite chronic diseases in history context to medical_history."""
    normalized = category
    if normalized not in {"diagnosis", "disease", "condition"}:
        return normalized

    content = (text or "").strip().lower()
    if not content:
        return normalized

    start = span[0] if span and span[0] is not None else prompt.lower().find(content)
    if start < 0:
        return normalized
    before = _window_before(prompt, start)
    combined = (before + content).lower()

    if any(pattern in combined for pattern in CURRENT_DIAGNOSIS_CONTEXT):
        return normalized

    for trigger in HISTORY_TRIGGER_PATTERNS:
        idx = before.rfind(trigger)
        if idx >= 0 and not _sentence_boundary_between(before[idx + len(trigger):]):
            return "medical_history"

    if content in CHRONIC_DISEASE_TERMS:
        if re.search(r"\bwith\s+(?:chronic\s+)?$", before) or re.search(r"\bknown\s+$", before):
            return "medical_history"
        if re.search(r"\bwith\s+(?:diabetes|hypertension|asthma|copd|coronary artery disease|chronic kidney disease)(?:\s+and\s+)?$", before):
            return "medical_history"

    return normalized
