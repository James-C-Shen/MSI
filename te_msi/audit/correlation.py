"""Fast-TIE versus Audit-TIE correlation and ranking diagnostics."""

from __future__ import annotations

import math
import statistics
from itertools import combinations
from typing import Any


def _pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    x_mean, y_mean = statistics.fmean(x), statistics.fmean(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - x_mean) ** 2 for a in x))
    den_y = math.sqrt(sum((b - y_mean) ** 2 for b in y))
    return numerator / (den_x * den_y) if den_x and den_y else None


def _rank(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        average = (cursor + 1 + end) / 2.0
        for position in range(cursor, end):
            ranks[indexed[position][0]] = average
        cursor = end
    return ranks


def _kendall(x: list[float], y: list[float]) -> float | None:
    concordant = discordant = 0
    for (x_left, y_left), (x_right, y_right) in combinations(zip(x, y), 2):
        left = (x_left - x_right) * (y_left - y_right)
        if left > 0:
            concordant += 1
        elif left < 0:
            discordant += 1
    denominator = concordant + discordant
    return (concordant - discordant) / denominator if denominator else None


def correlation_metrics(x: list[float], y: list[float]) -> dict[str, Any]:
    if len(x) != len(y) or not x:
        return {"n": 0, "pearson": None, "spearman": None, "kendall_tau": None, "mae": None, "rmse": None}
    ranks_x, ranks_y = _rank(x), _rank(y)
    errors = [left - right for left, right in zip(x, y)]
    return {
        "n": len(x),
        "pearson": _pearson(x, y),
        "spearman": _pearson(ranks_x, ranks_y),
        "kendall_tau": _kendall(x, y),
        "mae": statistics.fmean(abs(value) for value in errors),
        "rmse": math.sqrt(statistics.fmean(value * value for value in errors)),
    }


def pairwise_ranking_consistency(x: list[tuple[str, float]], y: list[tuple[str, float]]) -> float | None:
    x_map, y_map = dict(x), dict(y)
    names = sorted(set(x_map) & set(y_map))
    comparisons = concordant = 0
    for left, right in combinations(names, 2):
        x_delta = x_map[left] - x_map[right]
        y_delta = y_map[left] - y_map[right]
        if x_delta == 0 or y_delta == 0:
            continue
        comparisons += 1
        if x_delta * y_delta > 0:
            concordant += 1
    return concordant / comparisons if comparisons else None


def compare_pairs(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    return correlation_metrics([pair[0] for pair in pairs], [pair[1] for pair in pairs])
