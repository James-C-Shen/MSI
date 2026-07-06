"""Schema-based LOO and Monte Carlo Shapley scores."""

from __future__ import annotations

import random

from te_msi.dependency.schema_utility import compute_schema_utility
from te_msi.dependency.travel_schema import TravelTaskSchema


def _uid(unit) -> str:
    return str(getattr(unit, "uid", getattr(unit, "id", "")))


def compute_schema_loo_labels(
    units: list,
    schema: TravelTaskSchema,
) -> dict[str, float]:
    """Compute leave-one-out schema utility drops."""
    full_u = compute_schema_utility(units, schema, all_units=units)
    labels: dict[str, float] = {}
    for unit in units:
        subset = [candidate for candidate in units if candidate is not unit]
        ablated_u = compute_schema_utility(subset, schema, all_units=units)
        labels[_uid(unit)] = max(0.0, full_u - ablated_u)
    return labels


def compute_monte_carlo_schema_shapley(
    units: list,
    schema: TravelTaskSchema,
    num_samples: int = 64,
    seed: int = 42,
) -> dict[str, float]:
    """Estimate schema Shapley values with seeded random permutations."""
    if not units or num_samples <= 0:
        return {_uid(unit): 0.0 for unit in units}

    rng = random.Random(seed)
    contributions = {_uid(unit): 0.0 for unit in units}
    for _ in range(num_samples):
        permutation = list(units)
        rng.shuffle(permutation)
        selected: list = []
        prev_u = compute_schema_utility(selected, schema, all_units=units)
        for unit in permutation:
            new_u = compute_schema_utility(selected + [unit], schema, all_units=units)
            contributions[_uid(unit)] += new_u - prev_u
            selected.append(unit)
            prev_u = new_u
    return {uid: score / num_samples for uid, score in contributions.items()}


def normalize_shapley_scores(scores: dict[str, float], mode: str = "max") -> dict[str, float]:
    """Normalize Shapley-like scores by max, sum, or not at all."""
    if mode == "none":
        return dict(scores)
    if not scores:
        return {}
    if mode == "sum":
        denominator = sum(max(0.0, value) for value in scores.values())
    elif mode == "max":
        denominator = max(max(0.0, value) for value in scores.values())
    else:
        raise ValueError(f"Unsupported shapley normalization mode: {mode}")
    if denominator <= 0:
        return {uid: 0.0 for uid in scores}
    return {uid: max(0.0, value) / denominator for uid, value in scores.items()}

