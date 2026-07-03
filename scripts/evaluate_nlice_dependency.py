#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.training.nlice_metrics import compute_nlice_ranking_metrics  # noqa: E402


def load_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def aggregate_metrics(metric_rows: list[dict]) -> dict[str, float | int]:
    if not metric_rows:
        return {
            "records": 0,
            "seed_top1_rate": 0.0,
            "mean_seed_rank": 0.0,
            "masked_mean_score": 0.0,
            "remain_mean_score": 0.0,
            "masked_above_remain_rate": 0.0,
        }
    total = len(metric_rows)
    return {
        "records": total,
        "seed_top1_rate": _mean(row["seed_top1"] for row in metric_rows),
        "mean_seed_rank": _mean(row["seed_rank"] for row in metric_rows if row["seed_rank"] > 0),
        "masked_mean_score": _mean(row["masked_mean_score"] for row in metric_rows),
        "remain_mean_score": _mean(row["remain_mean_score"] for row in metric_rows),
        "masked_above_remain_rate": _mean(row["masked_above_remain_rate"] for row in metric_rows),
    }


def _mean(values) -> float:
    items = list(values)
    if not items:
        return 0.0
    return float(sum(items) / len(items))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NLICE dependency ranking metrics")
    parser.add_argument("--input", required=True, help="Converted NLICE JSONL")
    parser.add_argument(
        "--score-field",
        choices=["labels"],
        default="labels",
        help="Score source. 'labels' evaluates dependency_labels without loading a model.",
    )
    args = parser.parse_args()

    records = load_jsonl(args.input)
    metric_rows = []
    for record in records:
        if args.score_field == "labels":
            scores = record.get("dependency_labels", [])
        else:
            raise ValueError(f"Unsupported score field: {args.score_field}")
        if len(scores) != len(record.get("information_units", [])):
            continue
        metric_rows.append(compute_nlice_ranking_metrics(record, scores))

    print(json.dumps(aggregate_metrics(metric_rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
