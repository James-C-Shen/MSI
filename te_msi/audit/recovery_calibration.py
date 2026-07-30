"""Dependency-free temperature calibration and closed-set metrics."""

from __future__ import annotations

import math
from typing import Any, Iterable


CALIBRATION_ARTIFACT_VERSION = "recovery_probability_calibration_v3"
TEACHER_TEMPERATURE_ARTIFACT_VERSION = "recoverability_teacher_temperature_v1"
BRIER_DEFINITION_VERSION = "normalized_multiclass_brier_v1"


def temperature_softmax(logits: Iterable[float], temperature: float = 1.0) -> list[float]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    values = [float(value) / float(temperature) for value in logits]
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
        mean_confidence = sum(confidences[i] for i in indexes) / len(indexes) if indexes else None
        accuracy = sum(bool(correct[i]) for i in indexes) / len(indexes) if indexes else None
        output.append({
            "lower": lower, "upper": upper, "count": len(indexes),
            "lower_bound": lower, "upper_bound": upper, "support": len(indexes),
            "mean_confidence": mean_confidence,
            "accuracy": accuracy, "empirical_accuracy": accuracy,
            "absolute_gap": abs(accuracy - mean_confidence) if accuracy is not None else None,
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
        # The conventional multiclass Brier sum has range [0, 2].  Divide by
        # two so every reported probability metric has the same [0, 1] scale.
        brier += 0.5 * sum(
            (probability - (1.0 if index == target_index else 0.0)) ** 2
            for index, probability in enumerate(probabilities)
        )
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
        "brier_definition_version": BRIER_DEFINITION_VERSION,
        "ece": ece if valid else None,
        "reliability_bins": bins,
        "temperature": temperature,
    }


def calibrate_recovery_channels(
    calibration_rows: list[dict[str, Any]], heldout_rows: list[dict[str, Any]],
    *, attacker_profile_id: str, model_revision: str, dataset_hash: str,
    split_hash: str, min_support: int = 20,
    artifact_version: str = CALIBRATION_ARTIFACT_VERSION,
    use_dataset_hierarchy: bool = False,
) -> dict[str, Any]:
    channels = ("prior", "target", "observation")
    variant_for_channel = {"prior": "prior", "target": "target_channel", "observation": "full_observation"}
    temperatures: dict[str, float] = {}
    raw_calibration_metrics: dict[str, Any] = {}
    raw_heldout_metrics: dict[str, Any] = {}
    calibration_metrics: dict[str, Any] = {}
    heldout_metrics: dict[str, Any] = {}
    per_category_temperatures: dict[str, dict[str, float]] = {}
    per_category_support_counts: dict[str, dict[str, int]] = {}
    per_dataset_temperatures: dict[str, dict[str, float]] = {}
    per_dataset_support_counts: dict[str, dict[str, int]] = {}
    per_dataset_category_temperatures: dict[str, dict[str, dict[str, float]]] = {}
    per_dataset_category_support_counts: dict[str, dict[str, dict[str, int]]] = {}
    for channel in channels:
        variant = variant_for_channel[channel]
        fit_rows = [row for row in calibration_rows if row.get("variant") in {variant, channel}]
        test_rows = [row for row in heldout_rows if row.get("variant") in {variant, channel}]
        temperature = fit_temperature(fit_rows)
        temperatures[channel] = temperature
        raw_calibration_metrics[channel] = closed_set_metrics(fit_rows, 1.0)
        raw_heldout_metrics[channel] = closed_set_metrics(test_rows, 1.0)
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
        per_category_support_counts[channel] = {}
        for category in sorted({str(row.get("semantic_category", "unknown")) for row in fit_rows}):
            subset = [row for row in fit_rows if str(row.get("semantic_category", "unknown")) == category]
            per_category_support_counts[channel][category] = len(subset)
            if len(subset) >= min_support:
                per_category_temperatures[channel][category] = fit_temperature(subset)
        per_dataset_temperatures[channel] = {}
        per_dataset_support_counts[channel] = {}
        per_dataset_category_temperatures[channel] = {}
        per_dataset_category_support_counts[channel] = {}
        if use_dataset_hierarchy:
            datasets = sorted({str(row.get("dataset", "unknown")) for row in fit_rows})
            for dataset in datasets:
                dataset_rows = [row for row in fit_rows if str(row.get("dataset", "unknown")) == dataset]
                per_dataset_support_counts[channel][dataset] = len(dataset_rows)
                if len(dataset_rows) >= min_support:
                    per_dataset_temperatures[channel][dataset] = fit_temperature(dataset_rows)
                per_dataset_category_temperatures[channel][dataset] = {}
                per_dataset_category_support_counts[channel][dataset] = {}
                categories = sorted({str(row.get("semantic_category", "unknown")) for row in dataset_rows})
                for category in categories:
                    subset = [
                        row for row in dataset_rows
                        if str(row.get("semantic_category", "unknown")) == category
                    ]
                    per_dataset_category_support_counts[channel][dataset][category] = len(subset)
                    if len(subset) >= min_support:
                        per_dataset_category_temperatures[channel][dataset][category] = fit_temperature(subset)
    return {
        "version": artifact_version,
        "brier_definition_version": BRIER_DEFINITION_VERSION,
        "attacker_profile_id": attacker_profile_id,
        "model_revision": model_revision,
        "prompt_template_version": "recoverability_prompt_v2",
        "scorer_version": "candidate_logprob_v2",
        "dataset_hash": dataset_hash,
        "split_hash": split_hash,
        "global_temperature": temperatures,
        "per_category_temperatures": per_category_temperatures,
        # Explicit names make it impossible to mistake target-channel and
        # full-observation temperatures while preserving the v2 map for readers.
        "prior_global_temperature": temperatures.get("prior"),
        "target_global_temperature": temperatures.get("target"),
        "observation_global_temperature": temperatures.get("observation"),
        "prior_per_category": per_category_temperatures.get("prior", {}),
        "target_per_category": per_category_temperatures.get("target", {}),
        "observation_per_category": per_category_temperatures.get("observation", {}),
        "per_category_support_counts": per_category_support_counts,
        "per_dataset_temperatures": per_dataset_temperatures,
        "per_dataset_support_counts": per_dataset_support_counts,
        "per_dataset_category_temperatures": per_dataset_category_temperatures,
        "per_dataset_category_support_counts": per_dataset_category_support_counts,
        "backoff_order": ["dataset_category", "dataset", "global"] if use_dataset_hierarchy else ["category", "global"],
        "calibration_metrics": calibration_metrics,
        "heldout_metrics": heldout_metrics,
        "raw_calibration_metrics": raw_calibration_metrics,
        "raw_heldout_metrics": raw_heldout_metrics,
        "support_counts": {channel: calibration_metrics[channel]["count"] for channel in channels},
        "min_support": min_support,
    }


def apply_recovery_calibration(
    logits: Iterable[float],
    *,
    target_index: int,
    channel: str,
    semantic_category: str,
    dataset: str | None = None,
    artifact: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply a validated channel/category temperature to one candidate set.

    Raw and calibrated probabilities are returned together so callers never
    overwrite the model score.  Unsupported or stale artifacts back off to the
    raw probability and explicitly report ``calibrated=False``.
    """
    channel = {"target_channel": "target", "full_observation": "observation"}.get(channel, channel)
    values = [float(value) for value in logits]
    raw = temperature_softmax(values, 1.0)
    raw_target = raw[target_index] if 0 <= target_index < len(raw) else None
    result = {
        "raw_probability": raw_target,
        "calibrated_probability": None,
        "calibrated": False,
        "calibration_key": None,
        "calibration_support": None,
        "calibration_backoff": "no_artifact",
        "temperature": 1.0,
    }
    if not artifact:
        return result
    if artifact.get("version") not in {CALIBRATION_ARTIFACT_VERSION, TEACHER_TEMPERATURE_ARTIFACT_VERSION}:
        result["calibration_backoff"] = "unsupported_artifact_version"
        return result
    if artifact.get("brier_definition_version") != BRIER_DEFINITION_VERSION:
        result["calibration_backoff"] = "unsupported_brier_definition"
        return result

    resolved_dataset = str(dataset or "unknown")
    dataset_category = (
        artifact.get("per_dataset_category_temperatures", {})
        .get(channel, {}).get(resolved_dataset, {})
    )
    dataset_category_support = (
        artifact.get("per_dataset_category_support_counts", {})
        .get(channel, {}).get(resolved_dataset, {})
    )
    dataset_temperatures = artifact.get("per_dataset_temperatures", {}).get(channel, {})
    dataset_support = artifact.get("per_dataset_support_counts", {}).get(channel, {})
    per_category = artifact.get("per_category_temperatures", {}).get(channel, {})
    support_by_category = artifact.get("per_category_support_counts", {}).get(channel, {})
    if semantic_category in dataset_category:
        temperature = float(dataset_category[semantic_category])
        key = f"{channel}:{resolved_dataset}:{semantic_category}"
        support = dataset_category_support.get(semantic_category)
        backoff = "dataset_category"
    elif resolved_dataset in dataset_temperatures:
        temperature = float(dataset_temperatures[resolved_dataset])
        key = f"{channel}:{resolved_dataset}"
        support = dataset_support.get(resolved_dataset)
        backoff = "dataset"
    elif semantic_category in per_category and artifact.get("version") == CALIBRATION_ARTIFACT_VERSION:
        temperature = float(per_category[semantic_category])
        key = f"{channel}:{semantic_category}"
        support = support_by_category.get(semantic_category)
        backoff = "category"
    else:
        global_temperatures = artifact.get("global_temperature", {})
        if channel not in global_temperatures:
            result["calibration_backoff"] = "missing_channel"
            return result
        temperature = float(global_temperatures[channel])
        key = f"{channel}:global"
        support = artifact.get("support_counts", {}).get(channel)
        backoff = "global"
    probabilities = temperature_softmax(values, temperature)
    result.update({
        "calibrated_probability": probabilities[target_index] if 0 <= target_index < len(probabilities) else None,
        "calibrated": True,
        "calibration_key": key,
        "calibration_support": support,
        "calibration_backoff": backoff,
        "temperature": temperature,
    })
    return result


def apply_recovery_temperature_calibration(
    attack_result: dict[str, Any] | Any,
    calibration_artifact: dict[str, Any] | None,
    *,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Apply channel-specific calibration to a serialized attack result.

    This helper is intentionally lossless: raw probabilities and candidate
    scores remain untouched, while calibrated fields are populated only when
    a compatible artifact is actually available.
    """
    def get(name: str, default: Any = None) -> Any:
        return attack_result.get(name, default) if isinstance(attack_result, dict) else getattr(attack_result, name, default)

    metadata = get("metadata", {}) or {}
    channel_scores = metadata.get("variant_candidate_scores", {}) if isinstance(metadata, dict) else {}
    category = str(get("semantic_category", "unknown"))
    output: dict[str, Any] = {}
    channel_map = {
        "prior": "prior",
        "target_channel": "target",
        "full_observation": "observation",
    }
    for variant, channel in channel_map.items():
        scores = channel_scores.get(variant) if isinstance(channel_scores, dict) else None
        if not scores:
            continue
        logits = [float(score.get("mean_logprob", score.get("total_logprob", -1e9))) for score in scores]
        target_index = next((index for index, score in enumerate(scores) if score.get("is_target")), -1)
        result = apply_recovery_calibration(
            logits, target_index=target_index, channel=channel,
            semantic_category=category, dataset=dataset, artifact=calibration_artifact,
        )
        result["raw_vector"] = temperature_softmax(logits, 1.0)
        result["calibrated_vector"] = (
            temperature_softmax(logits, float(result["temperature"]))
            if result.get("calibrated") else None
        )
        output[variant] = result
    return output
