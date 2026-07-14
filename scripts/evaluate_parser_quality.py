#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.parser.evaluation import evaluate_parser_quality


def _rows(path: str):
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    value = json.loads(text)
    return value if isinstance(value, list) else value.get("rows", [value])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--category-map", help="Optional evaluation-only JSON mapping from fine to coarse categories")
    args = parser.parse_args()
    category_mapping = json.loads(Path(args.category_map).read_text(encoding="utf-8")) if args.category_map else None
    gold_rows = {str(row.get("sample_id")): row for row in _rows(args.gold)}
    pred_rows = {str(row.get("sample_id")): row for row in _rows(args.predictions)}
    gold, predicted = [], []
    for sample_id, row in gold_rows.items():
        for unit in row.get("information_units", row.get("units", [])):
            gold.append({**unit, "_sample_id": sample_id, "span": [sample_id, *(unit.get("span") or [])] if False else unit.get("span")})
        for unit in pred_rows.get(sample_id, {}).get("information_units", pred_rows.get(sample_id, {}).get("units", [])):
            predicted.append({**unit, "_sample_id": sample_id})
    # Evaluate per sample to prevent equal offsets in different prompts matching.
    sample_metrics = []
    for sample_id in sorted(gold_rows):
        sample_metrics.append(evaluate_parser_quality(
            gold_rows[sample_id].get("information_units", gold_rows[sample_id].get("units", [])),
            pred_rows.get(sample_id, {}).get("information_units", pred_rows.get(sample_id, {}).get("units", [])),
            iou_threshold=args.iou_threshold,
            category_mapping=category_mapping,
        ))
    result = {
        "sample_count": len(sample_metrics),
        "samples": sample_metrics,
        "category_map_path": args.category_map,
        "note": "Per-sample one-to-one metrics; aggregate counts should be summed by downstream report.",
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown:
        Path(args.markdown).write_text(f"# Parser evaluation v2\n\nSamples: {len(sample_metrics)}\n\nMatching: stable greedy one-to-one; IoU threshold: {args.iou_threshold}.\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
