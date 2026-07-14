#!/usr/bin/env python3
"""Evaluate a frozen Recoverability GBT exactly once on compact student_test rows."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_recoverability_gbt import _channel_metrics, _predict_rows, _rows
from te_msi.exposure.recoverability import RECOVERABILITY_PRIORS
from te_msi.exposure.recoverability_gbt import CHANNELS, GBTRecoverabilityEstimator
from te_msi.exposure.recoverability_gbt_baselines import fit_hierarchical_lookup, predict_hierarchical_lookup
from te_msi.exposure.recoverability_gbt_metrics import global_mean_baseline, regression_metrics


def _label(row: dict, channel: str) -> float:
    return float(row[f"label_p_{'obs' if channel == 'observation' else channel}"])


def _legacy(row: dict, channel: str) -> float:
    # The legacy proxy is action/strategy based, so it uses target features
    # even when compared with the prior channel.
    features = row["target_features"]
    action = str(features.get("action", "local"))
    strategy = str(features.get("transform_strategy", ""))
    if action == "local":
        value = 0.0
    elif action == "retain":
        value = 1.0
    else:
        value = float(RECOVERABILITY_PRIORS.get(strategy, 0.15 if action == "abstract" else 0.35))
    if channel == "target" and row.get("deterministic_target"):
        return 1.0
    if channel == "observation" and row.get("deterministic_observation"):
        return 1.0
    return value


def _metrics(rows: list[dict], predictions: dict[str, list[float]]) -> dict:
    return {
        channel: regression_metrics([_label(row, channel) for row in rows], predictions[channel])
        for channel in CHANNELS
    }


def _probability_diagnostics(labels: list[float], predictions: list[float], bins: int = 10) -> dict:
    actual, predicted = np.asarray(labels), np.asarray(predictions)
    ece = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        mask = (predicted >= lower) & (predicted <= upper if index == bins - 1 else predicted < upper)
        if mask.any():
            ece += float(mask.mean()) * abs(float(predicted[mask].mean()) - float(actual[mask].mean()))
    return {"brier": float(np.mean(np.square(predicted - actual))), "ece": ece}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-features", required=True)
    parser.add_argument("--test-features", required=True)
    parser.add_argument("--output-dir", default="outputs/recoverability_gbt_v1")
    parser.add_argument("--hierarchical-min-support", type=int, default=10)
    args = parser.parse_args()
    train = [row for row in _rows(args.train_features) if row["partition"] == "student_train"]
    test = [row for row in _rows(args.test_features) if row["partition"] == "student_test"]
    if not train or not test:
        raise SystemExit("Compact train and independent test feature rows must be non-empty")
    estimator = GBTRecoverabilityEstimator.load(args.model)
    gbt_objects = _predict_rows(estimator, test)
    gbt_predictions = {
        "prior": [item.p_prior_hat for item in gbt_objects],
        "target": [item.p_target_hat for item in gbt_objects],
        "observation": [item.p_obs_hat for item in gbt_objects],
    }
    means = global_mean_baseline(train)
    global_predictions = {channel: [means[channel]] * len(test) for channel in CHANNELS}
    legacy_predictions = {channel: [_legacy(row, channel) for row in test] for channel in CHANNELS}
    lookup = fit_hierarchical_lookup(train, min_support=args.hierarchical_min_support)
    hierarchical_predictions = {
        channel: [predict_hierarchical_lookup(lookup, row, channel)[0] for row in test]
        for channel in CHANNELS
    }
    comparison = {
        "global_mean": _metrics(test, global_predictions),
        "legacy_strategy_prior": _metrics(test, legacy_predictions),
        "hierarchical_lookup": _metrics(test, hierarchical_predictions),
        "gbt": _metrics(test, gbt_predictions),
    }
    comparison["gbt_beats_global_mean_observation"] = (
        comparison["gbt"]["observation"]["mae"] < comparison["global_mean"]["observation"]["mae"]
    )
    comparison["gbt_beats_hierarchical_observation"] = (
        comparison["gbt"]["observation"]["mae"] < comparison["hierarchical_lookup"]["observation"]["mae"]
    )
    per_dataset = {}
    for dataset in ("medqa", "casehold", "sharegpt", "wildchat"):
        indices = [index for index, row in enumerate(test) if row["dataset"] == dataset]
        if not indices:
            per_dataset[dataset] = {"count": 0}
            continue
        rows = [test[index] for index in indices]
        predictions = {channel: [gbt_predictions[channel][index] for index in indices] for channel in CHANNELS}
        per_dataset[dataset] = {"count": len(rows), "channels": _metrics(rows, predictions)}
        labels = [_label(row, "observation") for row in rows]
        per_dataset[dataset]["observation_probability_metrics"] = _probability_diagnostics(labels, predictions["observation"])
    policy = defaultdict(lambda: {"labels": [], "predictions": []})
    for row, prediction in zip(test, gbt_predictions["observation"]):
        policy[str(row["policy_name"])]["labels"].append(_label(row, "observation"))
        policy[str(row["policy_name"])]["predictions"].append(prediction)
    policy_report = {
        name: {
            "count": len(value["labels"]), "mean_teacher": float(np.mean(value["labels"])),
            "mean_gbt": float(np.mean(value["predictions"])),
        }
        for name, value in sorted(policy.items())
    }
    labels = np.asarray([_label(row, "observation") for row in test])
    predictions = np.asarray(gbt_predictions["observation"])
    actual_high, predicted_high = labels >= 0.7, predictions >= 0.7
    true_positive = int(np.sum(actual_high & predicted_high))
    high_risk = {
        "threshold": 0.7, "support": int(actual_high.sum()), "predicted_positive": int(predicted_high.sum()),
        "precision": true_positive / int(predicted_high.sum()) if predicted_high.any() else None,
        "recall": true_positive / int(actual_high.sum()) if actual_high.any() else None,
    }
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    values = {
        "test_metrics.json": comparison["gbt"],
        "baseline_comparison.json": comparison,
        "per_dataset_metrics.json": per_dataset,
        "policy_comparison.json": policy_report,
        "high_risk_detection.json": high_risk,
    }
    for name, value in values.items():
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    result = {
        "test_rows": len(test), "gbt_predict_calls": estimator.gbt_predict_calls,
        "gbt_beats_global_mean_observation": comparison["gbt_beats_global_mean_observation"],
        "gbt_beats_hierarchical_observation": comparison["gbt_beats_hierarchical_observation"],
        "per_dataset_counts": {name: value["count"] for name, value in per_dataset.items()},
    }
    print(json.dumps(result, indent=2))
    return 0 if result["gbt_beats_global_mean_observation"] and all(result["per_dataset_counts"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
