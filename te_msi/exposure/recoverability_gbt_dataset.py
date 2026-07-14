"""Helpers for PII-free Recoverability Student training rows."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any


def normalized_sample_weights(rows: list[dict[str, Any]]) -> list[float]:
    """Give every sample approximately equal total loss contribution."""
    policies = Counter(str(row["sample_id"]) for row in {
        (str(item["sample_id"]), str(item["policy_name"])): item for item in rows
    }.values())
    targets = Counter((str(row["sample_id"]), str(row["policy_name"])) for row in rows)
    raw = [
        1.0 / (policies[str(row["sample_id"])] * targets[(str(row["sample_id"]), str(row["policy_name"]))])
        for row in rows
    ]
    normalization = len(raw) / sum(raw) if raw else 1.0
    return [value * normalization for value in raw]


def validate_training_row(row: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    for channel in ("prior", "target", "observation"):
        features = row.get(f"{channel}_features")
        if channel != "observation" or features is not None:
            if not isinstance(features, dict):
                failures.append(f"{channel}_features_missing")
    for label in ("label_p_prior", "label_p_target", "label_p_obs"):
        value = row.get(label)
        if value is None or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
            failures.append(f"invalid_{label}")
    return failures
