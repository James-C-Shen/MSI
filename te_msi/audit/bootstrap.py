"""Cluster and paired bootstrap confidence intervals."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Callable


def bootstrap_ci(records: list[dict[str, Any]], metric_fn: Callable[[list[dict[str, Any]]], float], *, cluster_key: str = "sample_id", n_bootstrap: int = 2000, seed: int = 42, confidence_level: float = 0.95, strata_key: str | None = None) -> dict[str, Any]:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        clusters[str(record.get(cluster_key, ""))].append(record)
    cluster_ids = sorted(clusters)
    estimate = float(metric_fn(records)) if records else 0.0
    if not cluster_ids:
        return {"estimate": estimate, "lower_95": estimate, "upper_95": estimate, "n_clusters": 0, "n_records": 0, "bootstrap_samples": n_bootstrap}
    strata: dict[str, list[str]] = defaultdict(list)
    if strata_key:
        for cluster_id in cluster_ids:
            strata[str(clusters[cluster_id][0].get(strata_key, ""))].append(cluster_id)
    else:
        strata["all"] = cluster_ids
    rng = random.Random(seed)
    values = []
    for _ in range(n_bootstrap):
        sample: list[dict[str, Any]] = []
        for ids in strata.values():
            for chosen in rng.choices(ids, k=len(ids)):
                sample.extend(clusters[chosen])
        value = float(metric_fn(sample))
        values.append(max(0.0, min(1.0, value if math.isfinite(value) else 0.0)))
    values.sort()
    alpha = (1.0 - confidence_level) / 2.0
    lower = values[max(0, min(len(values) - 1, int(alpha * len(values))))]
    upper = values[max(0, min(len(values) - 1, int((1.0 - alpha) * len(values)) - 1))]
    return {"estimate": estimate, "lower_95": lower, "upper_95": upper, "n_clusters": len(cluster_ids), "n_records": len(records), "bootstrap_samples": n_bootstrap}


def paired_bootstrap_difference(records_a: list[dict[str, Any]], records_b: list[dict[str, Any]], metric_fn: Callable[[list[dict[str, Any]]], float], *, n_bootstrap: int = 2000, seed: int = 42) -> dict[str, Any]:
    by_a = defaultdict(list); by_b = defaultdict(list)
    for record in records_a: by_a[str(record.get("sample_id", ""))].append(record)
    for record in records_b: by_b[str(record.get("sample_id", ""))].append(record)
    common = sorted(set(by_a) & set(by_b))
    estimate = metric_fn([item for key in common for item in by_a[key]]) - metric_fn([item for key in common for item in by_b[key]]) if common else 0.0
    rng = random.Random(seed); values = []
    for _ in range(n_bootstrap):
        chosen = rng.choices(common, k=len(common)) if common else []
        values.append(metric_fn([item for key in chosen for item in by_a[key]]) - metric_fn([item for key in chosen for item in by_b[key]]))
    values.sort()
    return {"estimate": estimate, "lower_95": values[int(0.025 * len(values))] if values else estimate, "upper_95": values[max(0, int(0.975 * len(values)) - 1)] if values else estimate, "n_pairs": len(common), "bootstrap_samples": n_bootstrap}

