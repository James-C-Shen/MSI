from __future__ import annotations

from statistics import mean
from typing import Sequence

from te_msi.categories import normalize_semantic_category


def compute_nlice_ranking_metrics(record: dict, scores: Sequence[float]) -> dict[str, float | int]:
    """Compute NLICE-specific ranking metrics for IU dependency scores."""
    units = record.get("information_units", [])
    metadata = record.get("metadata", {})
    scored_units = [
        {
            "text": _unit_text(unit),
            "category": normalize_semantic_category(
                unit.get("semantic_category", unit.get("category", "unknown")),
                text=_unit_text(unit),
            ),
            "score": float(score),
        }
        for unit, score in zip(units, scores)
    ]
    symptom_units = [unit for unit in scored_units if unit["category"] == "symptom"]

    seed = metadata.get("seed_evidence", "")
    mask_symptoms = metadata.get("symptoms_mask", []) or []
    remain_symptoms = metadata.get("symptoms_remain", []) or []

    seed_units = [unit for unit in symptom_units if _matches_any(unit["text"], [seed])]
    masked_units = [unit for unit in symptom_units if _matches_any(unit["text"], mask_symptoms)]
    remain_units = [unit for unit in symptom_units if _matches_any(unit["text"], remain_symptoms)]

    ranked = sorted(symptom_units, key=lambda item: item["score"], reverse=True)
    seed_rank = _best_rank(ranked, seed_units)
    seed_top1 = 1.0 if seed_rank == 1 else 0.0

    masked_scores = [unit["score"] for unit in masked_units]
    remain_scores = [unit["score"] for unit in remain_units]

    return {
        "seed_rank": seed_rank,
        "seed_top1": seed_top1,
        "masked_mean_score": _mean_or_zero(masked_scores),
        "remain_mean_score": _mean_or_zero(remain_scores),
        "masked_above_remain_rate": _pairwise_above_rate(masked_scores, remain_scores),
    }


def _unit_text(unit: dict) -> str:
    return str(unit.get("raw_content", unit.get("text", "")))


def _matches_any(text: str, candidates: Sequence[str]) -> bool:
    normalized = text.strip().lower()
    for candidate in candidates:
        other = str(candidate).strip().lower()
        if other and (normalized == other or normalized in other or other in normalized):
            return True
    return False


def _best_rank(ranked_units: list[dict], target_units: list[dict]) -> int:
    if not ranked_units or not target_units:
        return 0
    target_texts = {unit["text"].strip().lower() for unit in target_units}
    for index, unit in enumerate(ranked_units, start=1):
        if unit["text"].strip().lower() in target_texts:
            return index
    return 0


def _mean_or_zero(values: Sequence[float]) -> float:
    return float(mean(values)) if values else 0.0


def _pairwise_above_rate(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right:
        return 0.0
    total = len(left) * len(right)
    wins = sum(1 for left_score in left for right_score in right if left_score > right_score)
    return wins / total
