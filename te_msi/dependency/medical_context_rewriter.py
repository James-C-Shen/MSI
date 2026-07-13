"""Context-aware category rewrites for medical Information Units."""

from __future__ import annotations

from dataclasses import dataclass
import re

from te_msi.categories import normalize_semantic_category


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


NEGATED_HISTORY_PREFIX_PATTERNS = (
    r"no\s+(?:prior\s+|past\s+|known\s+)?history\s+of\s*$",
    r"denies\s+(?:any\s+)?history\s+of\s*$",
    r"without\s+(?:prior\s+)?history\s+of\s*$",
    r"negative\s+history\s+of\s*$",
    r"no\s+pmh\s+of\s*$",
    r"pmh\s+negative\s+for\s*$",
    r"no\s+(?:previous|prior)\s*$",
    r"never\s+had\s*$",
    r"has\s+never\s+had\s*$",
)


@dataclass
class MedicalContextRewriteResult:
    """Context rewrite result with optional span-level text replacement."""

    category: str
    raw_content: str | None = None
    span: tuple[int, int] | None = None
    negated: bool = False
    debug_reason: str | None = None


def _window_before(prompt: str, start: int, width: int = 80) -> str:
    return prompt[max(0, start - width):start].lower()


def _sentence_boundary_between(text: str) -> bool:
    return any(mark in text for mark in ".?!;")


def _recent_clause(text: str) -> str:
    parts = re.split(r"[.?!;]", text)
    return parts[-1] if parts else text


def _strip_phrase_span(prompt: str, start: int, end: int) -> tuple[str, tuple[int, int]]:
    while start < end and prompt[start].isspace():
        start += 1
    while end > start and (prompt[end - 1].isspace() or prompt[end - 1] in ".,;:"):
        end -= 1
    return prompt[start:end], (start, end)


def _same_clause(left_context: str) -> bool:
    return not bool(re.search(r"[.?!;\n]", left_context))


def extract_negated_history_phrase(
    text: str,
    prompt: str,
    span: tuple[int, int] | None = None,
    window: int = 100,
) -> tuple[str, tuple[int, int]] | None:
    """Extract the complete negated-history phrase containing an IU."""
    content = (text or "").strip()
    if not content or not prompt:
        return None

    lower_prompt = prompt.lower()
    start = span[0] if span and span[0] is not None else lower_prompt.find(content.lower())
    end = span[1] if span and span[1] is not None else start + len(content)
    if start < 0 or end <= start:
        return None

    escaped = re.escape(content)
    region_start = max(0, start - window)
    region_end = min(len(prompt), end + 40)
    region = prompt[region_start:region_end]
    patterns = (
        rf"no\s+(?:prior\s+|past\s+|known\s+)?history\s+of\s+{escaped}\b",
        rf"denies\s+(?:any\s+)?history\s+of\s+{escaped}\b",
        rf"without\s+(?:prior\s+)?history\s+of\s+{escaped}\b",
        rf"without\s+(?:prior\s+)?{escaped}\b",
        rf"negative\s+history\s+of\s+{escaped}\b",
        rf"negative\s+for\s+{escaped}\b",
        rf"no\s+pmh\s+of\s+{escaped}\b",
        rf"pmh\s+negative\s+for\s+{escaped}\b",
        rf"no\s+(?:previous|prior)\s+{escaped}\b",
        rf"(?:has\s+)?never\s+had\s+{escaped}\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, region, flags=re.IGNORECASE):
            abs_start = region_start + match.start()
            abs_end = region_start + match.end()
            if abs_start <= start < abs_end and _same_clause(prompt[abs_start:start]):
                return _strip_phrase_span(prompt, abs_start, abs_end)
    return None


def detect_negated_medical_history_context(
    text: str,
    prompt: str,
    span: tuple[int, int] | None = None,
    window: int = 80,
) -> bool:
    """Return True when an IU appears in explicit negated history context."""
    if extract_negated_history_phrase(text, prompt, span, window=window):
        return True
    content = (text or "").strip()
    if not content:
        return False
    lower_prompt = prompt.lower()
    start = span[0] if span and span[0] is not None else lower_prompt.find(content.lower())
    end = span[1] if span and span[1] is not None else start + len(content)
    if start < 0 or end <= start:
        return False

    left = lower_prompt[max(0, start - window):start]
    recent_left = _recent_clause(left)
    escaped = re.escape(content.lower())
    nearby = lower_prompt[max(0, start - window):min(len(prompt), end + 30)]

    if any(re.search(pattern, recent_left, flags=re.IGNORECASE) for pattern in NEGATED_HISTORY_PREFIX_PATTERNS):
        return True

    phrase_patterns = (
        rf"no\s+(?:prior\s+|past\s+|known\s+)?history\s+of\s+{escaped}\b",
        rf"denies\s+(?:any\s+)?history\s+of\s+{escaped}\b",
        rf"without\s+(?:prior\s+)?history\s+of\s+{escaped}\b",
        rf"without\s+(?:prior\s+)?{escaped}\b",
        rf"negative\s+history\s+of\s+{escaped}\b",
        rf"negative\s+for\s+{escaped}\b",
        rf"no\s+pmh\s+of\s+{escaped}\b",
        rf"pmh\s+negative\s+for\s+{escaped}\b",
        rf"no\s+(?:previous|prior)\s+{escaped}\b",
        rf"never\s+had\s+{escaped}\b",
        rf"has\s+never\s+had\s+{escaped}\b",
    )
    return any(re.search(pattern, nearby, flags=re.IGNORECASE) for pattern in phrase_patterns)


def rewrite_medical_context_with_span(
    category: str,
    text: str,
    prompt: str,
    span: tuple[int, int] | None = None,
) -> MedicalContextRewriteResult:
    """Rewrite disease categories by local medical context, preserving span fixes."""
    normalized = normalize_semantic_category(category, text=text, domain="medical")
    if normalized not in {"diagnosis", "medical_history"}:
        return MedicalContextRewriteResult(category=normalized)

    content = (text or "").strip().lower()
    if not content:
        return MedicalContextRewriteResult(category=normalized)

    start = span[0] if span and span[0] is not None else prompt.lower().find(content)
    if start < 0:
        return MedicalContextRewriteResult(category=normalized)
    before = _window_before(prompt, start)
    combined = (before + content).lower()

    if any(pattern in combined for pattern in CURRENT_DIAGNOSIS_CONTEXT):
        return MedicalContextRewriteResult(category=normalized)

    negated_phrase = extract_negated_history_phrase(content, prompt, (start, start + len(content)))
    if negated_phrase:
        phrase, phrase_span = negated_phrase
        return MedicalContextRewriteResult(
            category="negated_medical_history",
            raw_content=phrase,
            span=phrase_span,
            negated=True,
            debug_reason="negated_history",
        )
    if detect_negated_medical_history_context(content, prompt, (start, start + len(content))):
        return MedicalContextRewriteResult(
            category="negated_medical_history",
            negated=True,
            debug_reason="negated_history",
        )

    for trigger in HISTORY_TRIGGER_PATTERNS:
        idx = before.rfind(trigger)
        if idx >= 0 and not _sentence_boundary_between(before[idx + len(trigger):]):
            return MedicalContextRewriteResult(category="medical_history", debug_reason="positive_history")

    if content in CHRONIC_DISEASE_TERMS:
        if re.search(r"\bwith\s+(?:chronic\s+)?$", before) or re.search(r"\bknown\s+$", before):
            return MedicalContextRewriteResult(category="medical_history", debug_reason="positive_history")
        if re.search(r"\bwith\s+(?:diabetes|hypertension|asthma|copd|coronary artery disease|chronic kidney disease)(?:\s+and\s+)?$", before):
            return MedicalContextRewriteResult(category="medical_history", debug_reason="positive_history")

    return MedicalContextRewriteResult(category=normalized)


def rewrite_medical_category_by_context(
    category: str,
    text: str,
    prompt: str,
    span: tuple[int, int] | None = None,
) -> str:
    """Rewrite disease categories by local medical context."""
    return rewrite_medical_context_with_span(category, text, prompt, span).category
