#!/usr/bin/env python3
"""Materialize the full four-dataset raw corpus for Recoverability GBDT.

This is an input interface, not a label generator.  The resulting JSONL must
first be processed by the MSI search to create policy_results.jsonl; only then
may the offline Teacher produce recovery labels for GBDT training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.baseline.operationalize_dm import DATASET_FILENAMES, load_operationalize_jsonl

DEFAULT_DATASETS = ("casehold", "medqa", "sharegpt", "wildchat")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/home/shenchenxi/Operationalize-Data-Minimization/Prefiltered datasets"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/recoverability_gbt_full_v1/prefiltered_full.jsonl"),
    )
    parser.add_argument("--datasets", nargs="+", choices=DEFAULT_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument(
        "--max-samples-per-dataset",
        type=int,
        default=None,
        help="Optional deterministic smoke limit; omit to retain every source row.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_samples_per_dataset is not None and args.max_samples_per_dataset <= 0:
        raise ValueError("--max-samples-per-dataset must be positive")

    rng = random.Random(args.seed)
    rows: list[dict] = []
    records: dict[str, dict] = {}
    seen: set[str] = set()
    for dataset in args.datasets:
        source = args.dataset_root / DATASET_FILENAMES[dataset]
        if not source.is_file():
            raise FileNotFoundError(f"Missing source dataset: {source}")
        dataset_rows = load_operationalize_jsonl(source, dataset)
        if args.max_samples_per_dataset is not None and len(dataset_rows) > args.max_samples_per_dataset:
            dataset_rows = rng.sample(dataset_rows, args.max_samples_per_dataset)
        for row in dataset_rows:
            value = dict(row)
            value["dataset"] = dataset
            task = dict(value.get("task") or {})
            task["metadata"] = {**dict(task.get("metadata") or {}), "dataset": dataset}
            value["task"] = task
            sample_id = str(value.get("sample_id") or "")
            if not sample_id or sample_id in seen:
                raise ValueError(f"Missing or duplicate sample_id: {sample_id!r}")
            seen.add(sample_id)
            rows.append(value)
        records[dataset] = {
            "source": str(source),
            "source_sha256": sha256(source),
            "rows": len(dataset_rows),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    manifest = {
        "version": "recoverability_gbt_prefiltered_full_v1",
        "dataset_root": str(args.dataset_root),
        "datasets": list(args.datasets),
        "max_samples_per_dataset": args.max_samples_per_dataset,
        "seed": args.seed,
        "records": records,
        "rows": len(rows),
        "output": str(args.output),
        "next_required_step": (
            "Run MSI search over this corpus to create policy_results.jsonl, then run "
            "run_recoverability_gbt_pipeline.py with that policy-results path."
        ),
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
