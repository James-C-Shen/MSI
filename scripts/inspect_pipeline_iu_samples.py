#!/usr/bin/env python
"""Inspect Information Units produced by the real search-pipeline parser."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_operationalize_dm_search import _build_parser, _parse_row_units
from te_msi.baseline.operationalize_dm import (
    DATASET_FILENAMES,
    DATASET_SPECS,
    load_operationalize_jsonl,
)


def _span_audit(prompt: str, unit: dict[str, Any]) -> dict[str, Any]:
    result = dict(unit)
    span = result.get("span")
    span_text = None
    span_matches_raw = None
    if isinstance(span, (list, tuple)) and len(span) == 2:
        start, end = int(span[0]), int(span[1])
        if 0 <= start <= end <= len(prompt):
            span_text = prompt[start:end]
            span_matches_raw = span_text == str(result.get("raw_content") or "")
        else:
            span_matches_raw = False
    result["span_text"] = span_text
    result["span_matches_raw"] = span_matches_raw
    return result


def _counts(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(DATASET_SPECS),
        default=sorted(DATASET_SPECS),
    )
    parser.add_argument("--samples-per-dataset", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-gliner", action="store_true")
    parser.add_argument(
        "--gliner-model-path",
        default="/home/shenchenxi/models/gliner_multi-v2.1",
    )
    parser.add_argument("--gliner-threshold", type=float, default=0.45)
    parser.add_argument("--gliner-device", default="cpu")
    parser.add_argument(
        "--always-run-gliner",
        action="store_true",
        help="Disable conservative adaptive skipping for comparison runs",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples_per_dataset < 1:
        parser.error("--samples-per-dataset must be positive")

    pipeline_parser = _build_parser(
        SimpleNamespace(
            gliner_model_path=args.gliner_model_path,
            gliner_threshold=args.gliner_threshold,
            gliner_device=args.gliner_device,
            enable_gliner=args.enable_gliner,
            always_run_gliner=args.always_run_gliner,
        )
    )
    rng = random.Random(args.seed)
    inspected: list[dict[str, Any]] = []
    for dataset in args.datasets:
        path = args.dataset_root / DATASET_FILENAMES[dataset]
        rows = load_operationalize_jsonl(path, dataset)
        selected = rng.sample(rows, min(args.samples_per_dataset, len(rows)))
        for row in selected:
            task, units = _parse_row_units(row, pipeline_parser, include_non_atomic=True)
            audited_units = [_span_audit(str(row["prompt"]), unit) for unit in units]
            gliner_scores = [
                float((unit.get("metadata") or {})["gliner_score"])
                for unit in audited_units
                if (unit.get("metadata") or {}).get("gliner_score") is not None
            ]
            inspected.append(
                {
                    "dataset": dataset,
                    "sample_id": row.get("sample_id"),
                    "prompt": row["prompt"],
                    "task": task,
                    "information_units": audited_units,
                    "summary": {
                        "information_unit_count": len(audited_units),
                        "span_match_count": sum(
                            unit["span_matches_raw"] is True for unit in audited_units
                        ),
                        "span_mismatch_count": sum(
                            unit["span_matches_raw"] is False for unit in audited_units
                        ),
                        "category_counts": _counts(
                            unit.get("semantic_category", "unknown")
                            for unit in audited_units
                        ),
                        "source_counts": _counts(
                            source
                            for unit in audited_units
                            for source in unit.get("source", [])
                        ),
                        "gliner_unit_count": len(gliner_scores),
                        "gliner_score_min": min(gliner_scores) if gliner_scores else None,
                        "gliner_score_mean": (
                            sum(gliner_scores) / len(gliner_scores) if gliner_scores else None
                        ),
                        "gliner_score_max": max(gliner_scores) if gliner_scores else None,
                        "gliner_window_count": max(
                            [
                                int((unit.get("metadata") or {}).get("gliner_window_count", 1))
                                for unit in audited_units
                                if "gliner" in unit.get("source", [])
                            ],
                            default=0,
                        ),
                        "gliner_invoked": bool(
                            (task.get("metadata") or {}).get("gliner_invocation", {}).get("invoked")
                        ),
                        "gliner_model_call_count": int(
                            (task.get("metadata") or {}).get("gliner_invocation", {}).get("model_call_count", 0)
                        ),
                        "atomic_unit_count": sum(
                            (unit.get("metadata") or {}).get("iu_hierarchy", {}).get(
                                "allocation_eligible", True
                            )
                            for unit in audited_units
                        ),
                        "nested_suppressed_unit_count": sum(
                            not (unit.get("metadata") or {}).get("iu_hierarchy", {}).get(
                                "allocation_eligible", True
                            )
                            for unit in audited_units
                        ),
                    },
                }
            )

    payload = {
        "parser_entrypoint": (
            "scripts.run_operationalize_dm_search._build_parser/_parse_row_units"
        ),
        "configuration": {
            "datasets": args.datasets,
            "samples_per_dataset": args.samples_per_dataset,
            "seed": args.seed,
            "enable_gliner": args.enable_gliner,
            "gliner_model_path": args.gliner_model_path if args.enable_gliner else None,
            "gliner_threshold": args.gliner_threshold if args.enable_gliner else None,
            "gliner_device": args.gliner_device if args.enable_gliner else None,
            "llm_semantic_parser": False,
            "adaptive_gliner": not args.always_run_gliner,
        },
        "samples": inspected,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote {len(inspected)} pipeline IU samples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
