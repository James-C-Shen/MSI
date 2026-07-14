"""Metrics and leakage-safe baselines for Recoverability Student evaluation."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.stats import pearsonr, spearmanr


def regression_metrics(labels: Iterable[float], predictions: Iterable[float], weights=None) -> dict[str, float | None]:
    actual = np.asarray(list(labels), dtype=float)
    predicted = np.asarray(list(predictions), dtype=float)
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Metrics require equal, non-empty label and prediction vectors")
    sample_weight = np.ones(len(actual)) if weights is None else np.asarray(list(weights), dtype=float)
    sample_weight = sample_weight / sample_weight.sum()
    errors = predicted - actual
    mean_actual = float(np.sum(sample_weight * actual))
    denominator = float(np.sum(sample_weight * np.square(actual - mean_actual)))
    pearson = pearsonr(actual, predicted).statistic if len(actual) > 1 and np.std(actual) > 1e-12 and np.std(predicted) > 1e-12 else None
    spearman = spearmanr(actual, predicted).statistic if len(actual) > 1 and np.std(actual) > 1e-12 and np.std(predicted) > 1e-12 else None
    return {
        "count": int(len(actual)),
        "mae": float(np.sum(sample_weight * np.abs(errors))),
        "rmse": float(math.sqrt(np.sum(sample_weight * np.square(errors)))),
        "median_absolute_error": float(np.median(np.abs(errors))),
        "r2": float(1.0 - np.sum(sample_weight * np.square(errors)) / denominator) if denominator > 1e-12 else None,
        "pearson": float(pearson) if pearson is not None and math.isfinite(float(pearson)) else None,
        "spearman": float(spearman) if spearman is not None and math.isfinite(float(spearman)) else None,
    }


def global_mean_baseline(train_rows: list[dict]) -> dict[str, float]:
    return {
        channel: float(np.average(
            [row[f"label_p_{'obs' if channel == 'observation' else channel}"] for row in train_rows],
            weights=[row.get("sample_weight", 1.0) for row in train_rows],
        ))
        for channel in ("prior", "target", "observation")
    }
