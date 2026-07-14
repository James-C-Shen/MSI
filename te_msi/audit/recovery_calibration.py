"""Dependency-free temperature calibration and closed-set metrics."""

from __future__ import annotations

import math
from typing import Any, Iterable


def temperature_softmax(logits: Iterable[float], temperature: float = 1.0) -> list[float]:
    values = [float(value) / float(temperature) for value in logits]
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not values:
        return []
    maximum = max(values)
    exponents = [math.exp(value - maximum) for value in values]
    denominator = sum(exponents) or 1.0
    return [value / denominator for value in exponents]


def fit_temperature(
    calibration_rows: list[dict[str, Any]],
    grid: Iterable[float] | None = None,
) -> float:
    """Fit only on the supplied calibration rows by minimizing candidate NLL."""
    candidates = list(grid or [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.0])
    if not calibration_rows:
        return 1.0
    def objective(temperature: float) -> float:
        total = 0.0
        count = 0
        for row in calibration_rows:
            logits = row.get("logits") or row.get("mean_logprobs") or []
            target_index = int(row.get("target_index", -1))
            probabilities = temperature_softmax(logits, temperature)
            if 0 <= target_index < len(probabilities):
                total -= math.log(max(probabilities[target_index], 1e-12))
                count += 1
        return total / count if count else float("inf")
    return min((float(value) for value in candidates if float(value) > 0), key=lambda value: (objective(value), value))


def reliability_bins(confidences: list[float], correct: list[bool], bin_count: int = 10) -> list[dict[str, Any]]:
    output = []
    for index in range(bin_count):
        lower, upper = index / bin_count, (index + 1) / bin_count
        indexes = [i for i, value in enumerate(confidences) if lower <= value <= upper if index == bin_count - 1 or value < upper]
        output.append({
            "lower": lower, "upper": upper, "count": len(indexes),
            "mean_confidence": sum(confidences[i] for i in indexes) / len(indexes) if indexes else None,
            "accuracy": sum(bool(correct[i]) for i in indexes) / len(indexes) if indexes else None,
        })
    return output


def closed_set_metrics(rows: list[dict[str, Any]], temperature: float = 1.0, bin_count: int = 10) -> dict[str, Any]:
    confidences: list[float] = []
    correctness: list[bool] = []
    nll = brier = reciprocal = 0.0
    top5 = 0
    valid = 0
    for row in rows:
        logits = row.get("logits") or row.get("mean_logprobs") or []
        target_index = int(row.get("target_index", -1))
        probabilities = temperature_softmax(logits, temperature)
        if not 0 <= target_index < len(probabilities):
            continue
        order = sorted(range(len(probabilities)), key=lambda index: probabilities[index], reverse=True)
        rank = order.index(target_index) + 1
        predicted = order[0]
        confidence = probabilities[predicted]
        is_correct = predicted == target_index
        confidences.append(confidence); correctness.append(is_correct)
        nll -= math.log(max(probabilities[target_index], 1e-12))
        brier += sum((probability - (1.0 if index == target_index else 0.0)) ** 2 for index, probability in enumerate(probabilities))
        reciprocal += 1.0 / rank
        top5 += int(rank <= 5)
        valid += 1
    bins = reliability_bins(confidences, correctness, bin_count)
    ece = sum(
        bucket["count"] / valid * abs(bucket["accuracy"] - bucket["mean_confidence"])
        for bucket in bins if bucket["count"] and valid
    )
    return {
        "count": valid,
        "top1_accuracy": sum(correctness) / valid if valid else None,
        "top5_accuracy": top5 / valid if valid else None,
        "mean_reciprocal_rank": reciprocal / valid if valid else None,
        "nll": nll / valid if valid else None,
        "brier_score": brier / valid if valid else None,
        "ece": ece if valid else None,
        "reliability_bins": bins,
        "temperature": temperature,
    }


def calibrate_recovery_channels(
    calibration_rows: list[dict[str, Any]], heldout_rows: list[dict[str, Any]],
    *, attacker_profile_id: str, model_revision: str, dataset_hash: str,
    split_hash: str, min_support: int = 20,
) -> dict[str, Any]:
    channels = ("prior", "target_channel", "full_observation")
    temperatures: dict[str, float] = {}
    calibration_metrics: dict[str, Any] = {}
    heldout_metrics: dict[str, Any] = {}
    per_category_temperatures: dict[str, dict[str, float]] = {}
    for channel in channels:
        fit_rows = [row for row in calibration_rows if row.get("variant") == channel]
        test_rows = [row for row in heldout_rows if row.get("variant") == channel]
        temperature = fit_temperature(fit_rows)
        temperatures[channel] = temperature
        calibration_metrics[channel] = closed_set_metrics(fit_rows, temperature)
        channel_metrics = closed_set_metrics(test_rows, temperature)
        grouped_reports: dict[str, dict[str, Any]] = {}
        for field in ("semantic_category", "strategy", "action", "candidate_count"):
            grouped_reports[field] = {}
            keys = sorted({str(row.get(field, "unknown")) for row in test_rows})
            for key in keys:
                subset = [row for row in test_rows if str(row.get(field, "unknown")) == key]
                grouped_reports[field][key] = closed_set_metrics(subset, temperature)
        channel_metrics["grouped"] = grouped_reports
        heldout_metrics[channel] = channel_metrics
        per_category_temperatures[channel] = {}
        for category in sorted({str(row.get("semantic_category", "unknown")) for row in fit_rows}):
            subset = [row for row in fit_rows if str(row.get("semantic_category", "unknown")) == category]
            if len(subset) >= min_support:
                per_category_temperatures[channel][category] = fit_temperature(subset)
    return {
        "version": "recovery_probability_calibration_v2",
        "attacker_profile_id": attacker_profile_id,
        "model_revision": model_revision,
        "prompt_template_version": "recoverability_prompt_v2",
        "scorer_version": "candidate_logprob_v2",
        "dataset_hash": dataset_hash,
        "split_hash": split_hash,
        "global_temperature": temperatures,
        "per_category_temperatures": per_category_temperatures,
        "calibration_metrics": calibration_metrics,
        "heldout_metrics": heldout_metrics,
        "support_counts": {channel: calibration_metrics[channel]["count"] for channel in channels},
        "min_support": min_support,
    }
