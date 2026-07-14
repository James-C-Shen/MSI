"""Loading and validation for hierarchical fast Recoverability calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def load_fast_recoverability_calibration(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_fast_recoverability_calibration(value)
    return value


def validate_fast_recoverability_calibration(value: dict[str, Any]) -> None:
    if not isinstance(value, dict) or value.get("version") not in {"fast_recoverability_calibration_v2", "fast_recoverability_calibration_v3"}:
        raise ValueError("Invalid fast Recoverability calibration artifact")
    if value.get("version") == "fast_recoverability_calibration_v3" and value.get("source_probabilities_calibrated") is not True:
        raise ValueError("Formal fast Recoverability calibration requires calibrated source probabilities")
    buckets = value.get("buckets")
    if not isinstance(buckets, dict):
        raise ValueError("Calibration artifact requires buckets")
    for key, entry in buckets.items():
        if not isinstance(entry, dict) or int(entry.get("support", -1)) < 0:
            raise ValueError(f"Invalid calibration bucket: {key}")
        for name, probability in entry.items():
            if "probability" in name or name in {"posterior_mean", "empirical_top1_success", "brier_score"}:
                if probability is not None and (not math.isfinite(float(probability)) or not 0 <= float(probability) <= 1):
                    raise ValueError(f"Invalid calibration probability: {key}.{name}")
