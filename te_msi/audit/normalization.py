"""Exact-match normalization for generative recovery audits."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"', "„": '"'})


def normalize_recovery_value(value: Any, *, normalize_numbers: bool = False) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).translate(_QUOTES).casefold().strip()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" \t\r\n.,;:!?，。；：！？()[]{}<>\"'")
    if normalize_numbers:
        text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    return text


def strict_match(candidate: Any, gold_values: list[str]) -> bool:
    return str(candidate or "") in {str(value) for value in gold_values}


def normalized_match(candidate: Any, gold_values: list[str]) -> bool:
    candidate_key = normalize_recovery_value(candidate)
    return bool(candidate_key) and candidate_key in {normalize_recovery_value(value) for value in gold_values}

