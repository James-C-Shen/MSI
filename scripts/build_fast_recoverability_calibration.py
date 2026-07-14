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


def build(rows: list[dict], alpha: float = 1.0, beta: float = 1.0, min_support: int = 20) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        for key in _keys(row): groups[key].append(row)
    buckets = {}
    for key, values in groups.items():
        successes = sum(bool(row.get("observation_top1_success")) for row in values)
        def mean(name):
            items = [float(row[name]) for row in values if row.get(name) is not None]
            return sum(items) / len(items) if items else None
        posterior=(successes + alpha) / (len(values) + alpha + beta)
        standard_error=math.sqrt(posterior*(1-posterior)/(len(values)+alpha+beta+1))
        buckets[key] = {
            "support": len(values),
            "empirical_top1_success": successes / len(values),
            "posterior_mean": posterior,
            "confidence_interval_95": [max(0.0,posterior-1.96*standard_error),min(1.0,posterior+1.96*standard_error)],
            "mean_calibrated_prior_probability": mean("prior_closed_set_probability"),
            "mean_calibrated_target_probability": mean("target_closed_set_probability"),
            "mean_calibrated_observation_probability": mean("observation_closed_set_probability"),
            "brier_score": mean("brier_score"),
        }
    return {
        "version": "fast_recoverability_calibration_v2", "min_support": min_support,
        "beta_smoothing": {"alpha": alpha, "beta": beta}, "buckets": buckets,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--input", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--alpha", type=float, default=1.0); parser.add_argument("--beta", type=float, default=1.0); parser.add_argument("--min-support", type=int, default=20)
    args=parser.parse_args(); rows=[json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    artifact=build(rows,args.alpha,args.beta,args.min_support); path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(artifact,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8"); return 0


if __name__ == "__main__": raise SystemExit(main())
