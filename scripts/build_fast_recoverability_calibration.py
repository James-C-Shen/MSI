#!/usr/bin/env python3
"""Build hierarchical Beta-smoothed fast Recoverability calibration buckets."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import math


def _keys(row: dict) -> list[str]:
    category = str(row.get("semantic_category", "unknown"))
    strategy = str(row.get("strategy", "unknown"))
    action = str(row.get("action", "unknown"))
    emission = str(row.get("emission_status", "unavailable"))
    return [f"{category}|{strategy}|{action}|{emission}", f"{category}|{strategy}|{action}", f"{category}|{action}", action, "global"]


def build(
    rows: list[dict], alpha: float = 1.0, beta: float = 1.0,
    min_support: int = 20, allow_uncalibrated: bool = False,
) -> dict:
    calibrated_names = (
        "calibrated_prior_closed_set_probability",
        "calibrated_target_closed_set_probability",
        "calibrated_observation_closed_set_probability",
    )
    legacy_calibrated_names = (
        "calibrated_prior_probability",
        "calibrated_target_probability",
        "calibrated_observation_probability",
    )
    def value(row: dict, preferred: str, legacy: str):
        return row.get(preferred) if row.get(preferred) is not None else row.get(legacy)
    missing = [
        index for index, row in enumerate(rows)
        if any(value(row, name, legacy) is None for name, legacy in zip(calibrated_names, legacy_calibrated_names))
    ]
    if missing and not allow_uncalibrated:
        raise ValueError(
            "Calibrated channel probabilities are required; pass --allow-uncalibrated "
            "only for diagnostic artifacts"
        )
    source_calibrated = not bool(missing)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        for key in _keys(row): groups[key].append(row)
    buckets = {}
    for key, values in groups.items():
        successes = sum(bool(row.get("observation_top1_success")) for row in values)
        def mean(name):
            items = [float(row[name]) for row in values if row.get(name) is not None]
            return sum(items) / len(items) if items else None
        def channel_mean(preferred: str, legacy: str):
            items = [float(value(row, preferred, legacy)) for row in values if value(row, preferred, legacy) is not None]
            return sum(items) / len(items) if items else None
        posterior=(successes + alpha) / (len(values) + alpha + beta)
        standard_error=math.sqrt(posterior*(1-posterior)/(len(values)+alpha+beta+1))
        buckets[key] = {
            "support": len(values),
            "empirical_top1_success": successes / len(values),
            "posterior_mean": posterior,
            "confidence_interval_95": [max(0.0,posterior-1.96*standard_error),min(1.0,posterior+1.96*standard_error)],
            "mean_calibrated_prior_probability": channel_mean(calibrated_names[0], legacy_calibrated_names[0]),
            "mean_calibrated_target_probability": channel_mean(calibrated_names[1], legacy_calibrated_names[1]),
            "mean_calibrated_observation_probability": channel_mean(calibrated_names[2], legacy_calibrated_names[2]),
            "brier_score": mean("brier_score"),
        }
    return {
        "version": "fast_recoverability_calibration_v3", "min_support": min_support,
        "beta_smoothing": {"alpha": alpha, "beta": beta}, "buckets": buckets,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_probabilities_calibrated": source_calibrated,
        "diagnostic_only": not source_calibrated,
        "source_probability_fields": calibrated_names if source_calibrated else legacy_calibrated_names,
    }


def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--input", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--alpha", type=float, default=1.0); parser.add_argument("--beta", type=float, default=1.0); parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--allow-uncalibrated", action="store_true")
    args=parser.parse_args(); rows=[json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    artifact=build(rows,args.alpha,args.beta,args.min_support,args.allow_uncalibrated); path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(artifact,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8"); return 0


if __name__ == "__main__": raise SystemExit(main())
