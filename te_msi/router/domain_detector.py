"""Rule-based task/domain detection for dependency model routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class DomainDetectionResult:
    task_type: str
    domain: str
    confidence: float
    matched_keywords: list[str]


TASK_TYPE_TO_DOMAIN = {
    "travel_planning": "travel",
    "tourism": "travel",
    "medical_diagnosis": "medical",
    "legal_holding_selection": "legal",
    "open_ended_chat": "open_dialogue",
}

TRAVEL_KEYWORDS = (
    "trip",
    "travel",
    "hotel",
    "train",
    "flight",
    "taxi",
    "restaurant",
    "itinerary",
    "destination",
    "budget",
    "wifi",
    "parking",
    "attraction",
    "museum",
    "holiday",
    "getaway",
    "tour",
    "route",
)

MEDICAL_KEYWORDS = (
    "patient",
    "symptom",
    "diagnosis",
    "diagnose",
    "likely diagnosis",
    "disease",
    "cough",
    "fever",
    "pain",
    "nasal congestion",
    "chest pain",
    "shortness of breath",
    "lab result",
    "wbc",
    "crp",
    "blood pressure",
    "heart rate",
    "vital signs",
    "medication",
    "allergy",
    "medical history",
    "presents with",
    "-year-old",
    "surgery",
)

LEGAL_KEYWORDS = (
    "<holding>",
    "holding",
    "court",
    "statute",
    "jurisdiction",
    "u.s.c.",
    "v.",
)


def _matches(prompt: str, keywords: tuple[str, ...]) -> list[str]:
    lower = prompt.lower()
    return [keyword for keyword in keywords if keyword in lower]


def detect_domain(prompt: str, task_type: Optional[str] = None) -> DomainDetectionResult:
    """Detect the domain used for parser/model routing."""
    if task_type and task_type not in {"auto", "general_qa"}:
        domain = TASK_TYPE_TO_DOMAIN.get(task_type)
        if domain:
            return DomainDetectionResult(
                task_type=task_type,
                domain=domain,
                confidence=1.0,
                matched_keywords=[task_type],
            )

    travel_matches = _matches(prompt, TRAVEL_KEYWORDS)
    medical_matches = _matches(prompt, MEDICAL_KEYWORDS)
    legal_matches = _matches(prompt, LEGAL_KEYWORDS)
    travel_score = len(travel_matches)
    medical_score = len(medical_matches)
    matched = travel_matches + medical_matches + legal_matches

    if legal_matches and len(legal_matches) > max(travel_score, medical_score):
        return DomainDetectionResult(
            task_type="legal_holding_selection",
            domain="legal",
            confidence=float(len(legal_matches)),
            matched_keywords=matched,
        )

    if travel_score >= 1 and medical_score >= 1:
        if abs(travel_score - medical_score) <= 1:
            return DomainDetectionResult(
                task_type="mixed",
                domain="mixed",
                confidence=float(min(travel_score, medical_score)),
                matched_keywords=matched,
            )

    if medical_score > travel_score:
        return DomainDetectionResult(
            task_type="medical_diagnosis",
            domain="medical",
            confidence=float(medical_score),
            matched_keywords=matched,
        )
    if travel_score > medical_score:
        return DomainDetectionResult(
            task_type="travel_planning",
            domain="travel",
            confidence=float(travel_score),
            matched_keywords=matched,
        )
    return DomainDetectionResult(
        task_type="generic",
        domain="generic",
        confidence=0.0,
        matched_keywords=matched,
    )
