"""Shared primitives for CaseHOLD leave-one-out dependency supervision.

The legal dependency target is deliberately task based: it measures the
change in a holding-selection model's probability of the gold option after an
information unit is hidden.  It does not reuse the medical slot priors.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable


LABELS = ("A", "B", "C", "D", "E")
REDACTION_TOKEN = "[REDACTED LEGAL EVIDENCE]"


def holding_selection_prompt(context: str, choices: Iterable[str]) -> str:
    """Build the fixed target-model prompt used for all LOO evaluations."""
    choices = [str(choice).strip() for choice in choices]
    if not 2 <= len(choices) <= len(LABELS):
        raise ValueError("CaseHOLD requires between two and five answer choices")
    option_lines = [f"{LABELS[index]}. {choice}" for index, choice in enumerate(choices)]
    return (
        "Select the legal holding that correctly fills the <HOLDING> position.\n"
        "Use only the supplied legal context. Return exactly one option letter.\n\n"
        f"LEGAL CONTEXT:\n{context.strip()}\n\n"
        "ANSWER OPTIONS:\n"
        + "\n".join(option_lines)
        + "\n\nFINAL ANSWER:"
    )


def replace_unit_with_redaction(
    prompt: str,
    *,
    start: int | None,
    end: int | None,
    text: str,
    replacement: str = REDACTION_TOKEN,
) -> str:
    """Hide exactly one parsed IU without changing the remaining context."""
    if start is not None and end is not None and 0 <= start <= end <= len(prompt):
        if prompt[start:end] == text:
            return prompt[:start] + replacement + prompt[end:]
    position = prompt.find(text)
    if position < 0:
        raise ValueError("Parsed legal IU text cannot be located in its source prompt")
    return prompt[:position] + replacement + prompt[position + len(text):]


def target_utility(scores: Iterable[Any]) -> tuple[float, int]:
    """Return gold-option probability and rank from CandidateLogProbScorer output."""
    for score in scores:
        if bool(getattr(score, "is_target", False)):
            probability = getattr(score, "raw_softmax_probability", None)
            if probability is None:
                probability = getattr(score, "probability")
            return float(probability), int(getattr(score, "rank", 0))
    raise ValueError("Candidate scorer did not return the gold legal option")


def loo_label(full_utility: float, ablated_utility: float) -> dict[str, float]:
    """Convert a signed holding-selection utility change to a valid regressor target."""
    signed_delta = float(full_utility) - float(ablated_utility)
    return {
        "full_utility": float(full_utility),
        "ablated_utility": float(ablated_utility),
        "signed_delta": signed_delta,
        "dependency_label": max(0.0, min(1.0, signed_delta)),
    }


def stable_partition(sample_id: str, train_ratio: float = 0.8) -> str:
    """Sample-level deterministic split, so all LOO units stay in one fold."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must lie strictly between zero and one")
    bucket = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if bucket < train_ratio else "validation"
