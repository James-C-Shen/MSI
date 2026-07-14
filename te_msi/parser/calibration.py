"""Stable calibration/held-out split utilities."""

from __future__ import annotations

import hashlib
from typing import Any, Iterable


def stable_calibration_split(sample_ids: Iterable[str], *, calibration_ratio: float = 0.6, seed: str = "medqa-boundary-v1") -> dict[str, list[str]]:
    if not 0.0 < calibration_ratio < 1.0:
        raise ValueError("calibration_ratio must be between 0 and 1")
    calibration: list[str] = []
    heldout: list[str] = []
    cutoff = int(calibration_ratio * (2**256 - 1))
    for sample_id in sorted(set(str(value) for value in sample_ids)):
        digest = int(hashlib.sha256(f"{seed}\0{sample_id}".encode("utf-8")).hexdigest(), 16)
        (calibration if digest <= cutoff else heldout).append(sample_id)
    return {"calibration": calibration, "heldout": heldout}


def select_threshold(
    rows: list[dict[str, Any]],
    *,
    minimum_precision: float | None = None,
) -> dict[str, Any] | None:
    """Select a calibrated threshold without inventing values for unsupported labels."""
    if minimum_precision is not None and not 0.0 <= minimum_precision <= 1.0:
        raise ValueError("minimum_precision must be in [0, 1]")
    eligible = [
        row for row in rows
        if minimum_precision is None or float(row.get("precision", 0.0)) >= minimum_precision
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (float(row.get("f1", 0.0)), float(row.get("precision", 0.0)), float(row.get("threshold", 0.0))),
    )
