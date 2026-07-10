"""Fixed Utility-v1 aggregation formulas."""

from __future__ import annotations

from typing import Any

from te_msi.exposure.utils import clamp


def compute_local_utility(
    task_score: float,
    reference_similarity: float,
    config: dict[str, Any],
) -> float:
    weights = config["local_utility_weights"]
    return clamp(weights["task_score"] * clamp(task_score) + weights["reference_semantic_similarity"] * clamp(reference_similarity))


def compute_formal_utility(
    task_score: float,
    reference_similarity: float,
    gpt_judge_score: float | None,
    config: dict[str, Any],
) -> float | None:
    if gpt_judge_score is None:
        return None
    weights = config["formal_utility_weights"]
    return clamp(
        weights["task_score"] * clamp(task_score)
        + weights["reference_semantic_similarity"] * clamp(reference_similarity)
        + weights["gpt_judge_score"] * clamp(gpt_judge_score)
    )


def compute_judge_score(dimensions: dict[str, float], config: dict[str, Any]) -> float:
    weights = config["gpt_judge_dimensions"]
    return clamp(sum(weights[name] * clamp(dimensions.get(name, 0.0)) for name in weights))
