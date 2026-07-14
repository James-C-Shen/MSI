#!/usr/bin/env python3
"""Offline per-label threshold sweep over cached GLiNER predictions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.categories import normalize_semantic_category
from te_msi.parser.evaluation import span_iou
from te_msi.parser.calibration import select_threshold


def _read(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="Cached JSONL: sample_id,label,score,span")
    parser.add_argument("--gold", required=True, help="JSONL rows with sample_id and information_units")
    parser.add_argument("--calibration-ids", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config-out", default="configs/gliner_medqa_thresholds_v1.json")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[value / 100 for value in range(20, 81, 5)])
    parser.add_argument("--objective", choices=["exact_f1", "iou_f1"], default="iou_f1")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--minimum-precision", type=float, default=None)
    args = parser.parse_args()
    ids = set(Path(args.calibration_ids).read_text(encoding="utf-8").split())
    predictions = [row for row in _read(args.predictions) if str(row.get("sample_id")) in ids]
    gold_rows = {str(row.get("sample_id")): row for row in _read(args.gold) if str(row.get("sample_id")) in ids}
    labels = sorted({normalize_semantic_category(row.get("label")) for row in predictions})
    sweep, selected, selected_details, unsupported = {}, {}, {}, {}
    for label in labels:
        gold = [(sample_id, unit) for sample_id, row in gold_rows.items() for unit in row.get("information_units", []) if normalize_semantic_category(unit.get("semantic_category")) == label]
        if not gold:
            unsupported[label] = {
                "reason": "zero_gold_support",
                "prediction_count": sum(normalize_semantic_category(row.get("label")) == label for row in predictions),
            }
            continue
        rows = []
        for threshold in args.thresholds:
            candidates = [row for row in predictions if normalize_semantic_category(row.get("label")) == label and float(row.get("score", 0.0)) >= threshold]
            used_gold: set[int] = set()
            tp = 0
            for prediction in sorted(candidates, key=lambda row: -float(row.get("score", 0.0))):
                matches = [
                    (index, unit) for index, (sample_id, unit) in enumerate(gold)
                    if index not in used_gold and sample_id == str(prediction.get("sample_id"))
                    and ((unit.get("span") == prediction.get("span")) if args.objective == "exact_f1" else span_iou(unit, prediction) >= args.iou_threshold)
                ]
                if matches:
                    used_gold.add(matches[0][0]); tp += 1
            fp, fn = len(candidates) - tp, len(gold) - tp
            precision, recall, f1 = _prf(tp, fp, fn)
            rows.append({"threshold": threshold, "precision": precision, "recall": recall, "f1": f1, "support": len(gold)})
        sweep[label] = rows
        best = select_threshold(rows, minimum_precision=args.minimum_precision)
        if best is None:
            unsupported[label] = {
                "reason": "no_threshold_meets_precision_floor",
                "gold_support": len(gold),
                "minimum_precision": args.minimum_precision,
            }
            continue
        selected[label] = best["threshold"]
        selected_details[label] = best
    Path(args.out).write_text(json.dumps({
        "objective": args.objective,
        "minimum_precision": args.minimum_precision,
        "labels": sweep,
        "selected": selected,
        "selected_details": selected_details,
        "unsupported_labels": unsupported,
        "calibration_only": True,
    }, indent=2) + "\n", encoding="utf-8")
    config_path = Path(args.config_out); config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
