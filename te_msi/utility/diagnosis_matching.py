"""Deterministic medical diagnosis extraction and gold matching."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from te_msi.utility.schemas import DiagnosisMatchResult


PRIMARY_PATTERNS = (
    re.compile(r"(?:the\s+)?(?:most\s+)?likely\s+diagnosis\s*(?:is|:)\s*([^\n.;]+)", re.I),
    re.compile(r"most\s+likely\s*(?:is|diagnosis\s*(?:is|:))?\s*([^\n.;]+)", re.I),
    re.compile(r"(?:primary\s+)?diagnosis\s*(?:is|:)\s*([^\n.;]+)", re.I),
    re.compile(r"answer\s*:\s*([^\n.;]+)", re.I),
)
BOLD_PATTERN = re.compile(r"\*\*([^*]{2,160})\*\*")


def normalize_diagnosis_name(text: str | None) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    value = value.replace("/", " ")
    value = re.sub(r"[\(\)\[\]{}]", " ", value)
    value = re.sub(r"[^\w\s+-]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip(" -+")
    return value


def _boundary_position(normalized_text: str, normalized_candidate: str) -> int | None:
    if not normalized_candidate:
        return None
    match = re.search(rf"(?<!\w){re.escape(normalized_candidate)}(?!\w)", normalized_text)
    return None if match is None else match.start()


def _deduplicate(values: Iterable[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = normalize_diagnosis_name(value)
        if key and key not in seen:
            seen.add(key)
            output.append(value)
    return output


def extract_ranked_diagnoses(
    response: str,
    options: list[str],
    gold_answer: str,
) -> DiagnosisMatchResult:
    response = str(response or "")
    candidates = _deduplicate([str(option) for option in options if str(option).strip()] + [gold_answer])
    normalized_response = normalize_diagnosis_name(response)
    normalized_candidates = {candidate: normalize_diagnosis_name(candidate) for candidate in candidates}
    primary_candidates: list[str] = []
    evidence: list[str] = []

    for pattern in PRIMARY_PATTERNS:
        match = pattern.search(response[:1000])
        if match:
            segment = normalize_diagnosis_name(match.group(1))
            segment_matches: list[tuple[int, str]] = []
            for candidate, normalized in normalized_candidates.items():
                position = _boundary_position(segment, normalized)
                if position is not None:
                    segment_matches.append((position, candidate))
            primary_candidates.extend(candidate for _, candidate in sorted(segment_matches))
            if primary_candidates:
                evidence.append(f"primary_pattern:{match.group(0)[:200]}")
                break

    if not primary_candidates:
        for bold in BOLD_PATTERN.findall(response[:1000]):
            normalized_bold = normalize_diagnosis_name(bold)
            for candidate, normalized in normalized_candidates.items():
                if _boundary_position(normalized_bold, normalized) is not None:
                    primary_candidates.append(candidate)
            if primary_candidates:
                evidence.append(f"markdown_bold:{bold[:160]}")
                break

    positions: list[tuple[int, int, str]] = []
    for option_index, candidate in enumerate(candidates):
        position = _boundary_position(normalized_response, normalized_candidates[candidate])
        if position is not None:
            positions.append((position, option_index, candidate))
    positions.sort()
    ranked = _deduplicate(primary_candidates + [candidate for _, _, candidate in positions])
    if not primary_candidates and positions and positions[0][0] <= len(normalize_diagnosis_name(response[:300])):
        evidence.append("candidate_in_first_300_chars")
    if positions:
        evidence.append("option_boundary_match")

    gold_normalized = normalize_diagnosis_name(gold_answer)
    ranked_normalized = [normalize_diagnosis_name(candidate) for candidate in ranked]
    gold_mentioned = gold_normalized in ranked_normalized
    gold_rank = ranked_normalized.index(gold_normalized) + 1 if gold_mentioned else None
    primary = ranked[0] if ranked else None
    primary_correct = bool(primary and normalize_diagnosis_name(primary) == gold_normalized)
    top1_correct = gold_rank == 1
    top3_correct = gold_rank is not None and gold_rank <= 3
    task_score = 1.0 if top1_correct else 0.5 if top3_correct else 0.0
    ambiguous = len(ranked) > 1 and not primary_candidates
    return DiagnosisMatchResult(
        extracted_primary_diagnosis=primary,
        ranked_diagnoses=ranked,
        gold_answer=str(gold_answer),
        normalized_gold=gold_normalized,
        primary_correct=primary_correct,
        gold_mentioned=gold_mentioned,
        gold_rank=gold_rank,
        top1_correct=top1_correct,
        top3_correct=top3_correct,
        task_score=task_score,
        ambiguous=ambiguous,
        evidence=evidence,
    )
