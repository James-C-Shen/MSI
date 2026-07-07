"""Leave-one-out and Monte Carlo Shapley labels for medical schemas."""

from __future__ import annotations

import itertools
import random

from te_msi.dependency.medical_schema import MedicalTaskSchema
from te_msi.dependency.medical_schema_utility import compute_medical_schema_utility


def _uid(unit) -> str:
    return str(getattr(unit, "uid", getattr(unit, "id", "")))


def compute_medical_schema_loo_labels(
    units: list,
    schema: MedicalTaskSchema,
    prompt: str | None = None,
) -> dict[str, float]:
    """Compute leave-one-out utility deltas for medical units."""
    full = compute_medical_schema_utility(units, schema, all_units=units, prompt=prompt)
    scores: dict[str, float] = {}
    for idx, unit in enumerate(units):
        remaining = units[:idx] + units[idx + 1 :]
        ablated = compute_medical_schema_utility(remaining, schema, all_units=units, prompt=prompt)
        scores[_uid(unit)] = max(0.0, full - ablated)
    return scores


def compute_monte_carlo_medical_schema_shapley(
    units: list,
    schema: MedicalTaskSchema,
    num_samples: int = 64,
    seed: int = 42,
    prompt: str | None = None,
) -> dict[str, float]:
    """Approximate medical Shapley values with random permutations."""
    if not units:
        return {}
    rng = random.Random(seed)
    scores = {_uid(unit): 0.0 for unit in units}
    permutations: list[tuple] = []
    if len(units) <= 7 and num_samples >= 5040:
        permutations = list(itertools.permutations(units))
    else:
        for _ in range(max(1, num_samples)):
            perm = list(units)
            rng.shuffle(perm)
            permutations.append(tuple(perm))

    for perm in permutations:
        selected: list = []
        prev = compute_medical_schema_utility(selected, schema, all_units=units, prompt=prompt)
        for unit in perm:
            selected.append(unit)
            current = compute_medical_schema_utility(selected, schema, all_units=units, prompt=prompt)
            scores[_uid(unit)] += max(0.0, current - prev)
            prev = current

    scale = 1.0 / len(permutations)
    return {uid: round(value * scale, 6) for uid, value in scores.items()}
