"""Train-only baselines for Recoverability Student comparisons."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def _keys(row: dict[str, Any], channel: str) -> list[str]:
    features = row[f"{channel}_features"]
    dataset = str(features.get("dataset"))
    category = str(features.get("semantic_category"))
    action = str(features.get("action", "unknown"))
    strategy = str(features.get("transform_strategy", "unknown"))
    emission = str(features.get("emission_status", "unknown"))
    return [
        f"full|{dataset}|{category}|{strategy}|{action}|{emission}",
        f"dataset_category_action|{dataset}|{category}|{action}",
        f"category_action|{category}|{action}",
        f"action|{action}",
        "global",
    ]


def fit_hierarchical_lookup(rows: list[dict[str, Any]], min_support: int = 10) -> dict[str, Any]:
    artifact: dict[str, Any] = {"min_support": min_support, "channels": {}}
    for channel in ("prior", "target", "observation"):
        label = f"label_p_{'obs' if channel == 'observation' else channel}"
        buckets = defaultdict(list)
        for row in rows:
            for key in _keys(row, channel):
                buckets[key].append(float(row[label]))
        artifact["channels"][channel] = {
            key: {"mean": sum(values) / len(values), "support": len(values)}
            for key, values in buckets.items()
        }
    return artifact


def predict_hierarchical_lookup(artifact: dict[str, Any], row: dict[str, Any], channel: str) -> tuple[float, str]:
    buckets = artifact["channels"][channel]
    minimum = int(artifact.get("min_support", 1))
    for key in _keys(row, channel):
        bucket = buckets.get(key)
        if bucket and (key == "global" or int(bucket["support"]) >= minimum):
            return float(bucket["mean"]), key
    raise ValueError("Hierarchical Recoverability baseline has no global bucket")
