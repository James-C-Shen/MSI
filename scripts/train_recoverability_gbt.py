#!/usr/bin/env python3
"""Select and train the three Recoverability GBT Student channels."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import sklearn
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.exposure.recoverability_features import feature_schema_artifact
from te_msi.exposure.recoverability_gbt import (
    CHANNELS,
    GBTRecoverabilityArtifactMetadata,
    GBTRecoverabilityEstimator,
    _matrix,
    _pipeline,
    probability_to_logit,
)
from te_msi.exposure.recoverability_gbt_metrics import global_mean_baseline, regression_metrics


SEARCH_CONFIGS = [
    {"learning_rate": .03, "max_iter": 200, "max_leaf_nodes": 7, "max_depth": 4, "min_samples_leaf": 10, "l2_regularization": .1},
    {"learning_rate": .05, "max_iter": 100, "max_leaf_nodes": 15, "max_depth": 4, "min_samples_leaf": 10, "l2_regularization": .1},
    {"learning_rate": .05, "max_iter": 200, "max_leaf_nodes": 15, "max_depth": None, "min_samples_leaf": 20, "l2_regularization": .1},
    {"learning_rate": .05, "max_iter": 400, "max_leaf_nodes": 31, "max_depth": 8, "min_samples_leaf": 20, "l2_regularization": 1.0},
    {"learning_rate": .10, "max_iter": 100, "max_leaf_nodes": 7, "max_depth": 4, "min_samples_leaf": 10, "l2_regularization": 0.0},
    {"learning_rate": .10, "max_iter": 200, "max_leaf_nodes": 15, "max_depth": 8, "min_samples_leaf": 20, "l2_regularization": .1},
    {"learning_rate": .03, "max_iter": 400, "max_leaf_nodes": 15, "max_depth": None, "min_samples_leaf": 50, "l2_regularization": 1.0},
    {"learning_rate": .05, "max_iter": 200, "max_leaf_nodes": 7, "max_depth": 8, "min_samples_leaf": 50, "l2_regularization": 0.0},
    {"learning_rate": .10, "max_iter": 100, "max_leaf_nodes": 31, "max_depth": None, "min_samples_leaf": 50, "l2_regularization": 1.0},
    {"learning_rate": .03, "max_iter": 200, "max_leaf_nodes": 31, "max_depth": 8, "min_samples_leaf": 20, "l2_regularization": 0.0},
    {"learning_rate": .05, "max_iter": 100, "max_leaf_nodes": 7, "max_depth": None, "min_samples_leaf": 20, "l2_regularization": 1.0},
    {"learning_rate": .10, "max_iter": 400, "max_leaf_nodes": 15, "max_depth": 4, "min_samples_leaf": 50, "l2_regularization": .1},
]


def _rows(path: str) -> list[dict]:
    source = Path(path)
    paths = sorted(source.rglob("shard_*.features.jsonl.gz")) if source.is_dir() else [source]
    if not paths:
        raise ValueError(f"No compact feature shards below {source}")
    rows = []
    for item in paths:
        opener = gzip.open if item.suffix == ".gz" else open
        with opener(item, "rt", encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def _eligible(rows, channel):
    return [row for row in rows if not (
        channel == "target" and row.get("deterministic_target")
        or channel == "observation" and row.get("deterministic_observation")
    )]


def _select(channel, train, validation, progress):
    feature_names = GBTRecoverabilityEstimator.channel_features[channel]
    label = f"label_p_{'obs' if channel == 'observation' else channel}"
    train, validation = _eligible(train, channel), _eligible(validation, channel)
    x_train = _matrix((row[f"{channel}_features"] for row in train), feature_names)
    x_validation = _matrix((row[f"{channel}_features"] for row in validation), feature_names)
    y_train = np.asarray([probability_to_logit(row[label]) for row in train])
    weights = np.asarray([row.get("sample_weight", 1.0) for row in train])
    trials = []
    iterator = tqdm(SEARCH_CONFIGS, desc=f"Tune {channel}", disable=not progress)
    for parameters in iterator:
        model = _pipeline(feature_names, parameters)
        model.fit(x_train, y_train, model__sample_weight=weights)
        probabilities = 1.0 / (1.0 + np.exp(-model.predict(x_validation)))
        metrics = regression_metrics([row[label] for row in validation], probabilities)
        trials.append({"hyperparameters": parameters, "metrics": metrics})
    trials.sort(key=lambda item: (item["metrics"]["mae"], item["metrics"]["rmse"], -(item["metrics"]["spearman"] or -1)))
    return trials[0], trials


def _predict_rows(estimator, rows):
    predictions = []
    for row in rows:
        result = estimator.predict(
            prior_features=row["prior_features"], target_features=row["target_features"],
            observation_features=row["observation_features"],
            deterministic_evidence=row["deterministic_evidence"],
        )
        predictions.append(result)
    return predictions


def _channel_metrics(rows, predictions):
    output = {}
    for channel, attribute in (("prior", "p_prior_hat"), ("target", "p_target_hat"), ("observation", "p_obs_hat")):
        label = f"label_p_{'obs' if channel == 'observation' else channel}"
        output[channel] = regression_metrics([row[label] for row in rows], [getattr(item, attribute) for item in predictions])
        output[channel]["sample_balanced"] = regression_metrics(
            [row[label] for row in rows], [getattr(item, attribute) for item in predictions],
            [row.get("sample_weight", 1.0) for row in rows],
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model-dir", default="models/recoverability_gbt_smoke_v1")
    parser.add_argument("--output-dir", default="outputs/recoverability_gbt_smoke_v1")
    parser.add_argument("--split", default="configs/recoverability_gbt_primary_split_v1.json")
    parser.add_argument("--temperature-artifact", required=True)
    parser.add_argument("--teacher-model-profile", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--prompt-version", default="recoverability_prompt_v2")
    parser.add_argument("--scorer-version", default="candidate_logprob_v2")
    parser.add_argument("--candidate-count", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="label the artifact as plumbing smoke, never formal")
    parser.add_argument(
        "--defer-test", action="store_true",
        help="freeze after validation without reading or evaluating student_test",
    )
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    rows = _rows(args.input)
    partitions = {name: [row for row in rows if row["partition"] == name] for name in ("student_train", "student_validation", "student_test")}
    if not partitions["student_train"] or not partitions["student_validation"]:
        raise ValueError("student_train and student_validation must both be non-empty")
    if not args.defer_test and not partitions["student_test"]:
        raise ValueError("student_test must be non-empty unless --defer-test is used")
    selected, trials = {}, {}
    for channel in CHANNELS:
        best, channel_trials = _select(channel, partitions["student_train"], partitions["student_validation"], not args.no_progress)
        selected[channel], trials[channel] = best["hyperparameters"], channel_trials
    split, temperature = json.loads(Path(args.split).read_text()), json.loads(Path(args.temperature_artifact).read_text())
    schema = feature_schema_artifact()
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        git_commit = "unknown"
    metadata = GBTRecoverabilityArtifactMetadata(
        created_at=datetime.now(timezone.utc).isoformat(), git_commit=git_commit,
        dataset_hashes=split.get("dataset_hashes", {}), feature_schema_hash=schema["schema_hash"],
        attacker_profile_id=args.attacker_profile, candidate_count_policy=args.candidate_count,
        teacher_model_profile=args.teacher_model_profile, prompt_version=args.prompt_version,
        scorer_version=args.scorer_version, split_hash=split.get("split_hash", ""),
        temperature_artifact_hash=temperature.get("artifact_hash", ""), tokenizer=temperature.get("tokenizer", ""),
        sklearn_version=sklearn.__version__, python_version=platform.python_version(),
        partition_counts={key: len(value) for key, value in partitions.items()},
        deterministic_rule_counts={
            "target": sum(row.get("deterministic_target", False) for row in rows),
            "observation": sum(row.get("deterministic_observation", False) for row in rows),
        },
    )
    estimator = GBTRecoverabilityEstimator.fit(partitions["student_train"], metadata=metadata, hyperparameters=selected)
    estimator.fit_calibrators(partitions["student_validation"])
    validation_predictions = _predict_rows(estimator, partitions["student_validation"])
    metadata.validation_metrics = _channel_metrics(partitions["student_validation"], validation_predictions)
    baseline = {}
    dataset_coverage = {dataset: 0 for dataset in ("medqa", "casehold", "sharegpt", "wildchat")}
    beats_global = False
    if not args.defer_test:
        test_predictions = _predict_rows(estimator, partitions["student_test"])
        metadata.test_metrics = _channel_metrics(partitions["student_test"], test_predictions)
        means = global_mean_baseline(partitions["student_train"])
        baseline = {
            channel: regression_metrics(
                [row[f"label_p_{'obs' if channel == 'observation' else channel}"] for row in partitions["student_test"]],
                [means[channel]] * len(partitions["student_test"]),
            ) for channel in CHANNELS
        }
        dataset_coverage = {dataset: sum(row["dataset"] == dataset for row in partitions["student_test"]) for dataset in dataset_coverage}
        beats_global = metadata.test_metrics["observation"]["mae"] < baseline["observation"]["mae"]
    metadata.status = (
        "recoverability_gbt_smoke_v1" if args.smoke else
        "formal_candidate_pending_acceptance" if args.defer_test or (beats_global and all(dataset_coverage.values())) else
        "experimental_failed_validation"
    )
    model_dir, output_dir = Path(args.model_dir), Path(args.output_dir)
    model_dir.mkdir(parents=True, exist_ok=True); output_dir.mkdir(parents=True, exist_ok=True)
    artifact_name = (
        "recoverability_gbt_smoke_v1.joblib" if args.smoke else
        "recoverability_gbt_v1.joblib" if metadata.status.startswith("formal") else
        "recoverability_gbt_experimental.joblib"
    )
    artifact_path = model_dir / artifact_name
    digest = estimator.save(str(artifact_path))
    (model_dir / "model_card.md").write_text(
        "# Recoverability GBT Student\n\n"
        f"Status: `{metadata.status}`\n\n"
        "This model approximates a fixed closed-set Qwen Teacher, attacker profile, candidate universe, prompt, and scorer. "
        "It is not an attacker-independent open-world probability.\n",
        encoding="utf-8",
    )
    comparison = {"global_mean": baseline, "gbt": metadata.test_metrics, "gbt_beats_global_mean_observation": beats_global}
    outputs = [("validation_metrics.json", {"selected": selected, "trials": trials, "metrics": metadata.validation_metrics})]
    if not args.defer_test:
        outputs.extend((("test_metrics.json", metadata.test_metrics), ("baseline_comparison.json", comparison), ("per_dataset_metrics.json", dataset_coverage)))
    for name, value in outputs:
        (output_dir / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    result = {
        "status": metadata.status, "artifact": str(artifact_path), "artifact_hash": digest,
        "test_deferred": args.defer_test, "dataset_test_targets": dataset_coverage, **comparison,
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if args.smoke or metadata.status.startswith("formal") else 2


if __name__ == "__main__":
    raise SystemExit(main())
