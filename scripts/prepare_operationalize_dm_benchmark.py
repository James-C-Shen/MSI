#!/usr/bin/env python
"""Normalize the four Operationalize-Data-Minimization datasets for TE-MSI."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.baseline.operationalize_dm import DATASET_FILENAMES, DATASET_SPECS, load_operationalize_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Path to baseline 'Prefiltered datasets'")
    parser.add_argument("--output", required=True)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_SPECS), default=sorted(DATASET_SPECS))
    parser.add_argument("--sample-count-per-dataset", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.dataset_root)
    rng = random.Random(args.seed)
    output_rows: list[dict] = []
    manifest = {
        "source_root": str(root),
        "datasets": list(args.datasets),
        "sample_count_per_dataset": args.sample_count_per_dataset,
        "seed": args.seed,
        "records": {},
    }
    for dataset in args.datasets:
        path = root / DATASET_FILENAMES[dataset]
        if not path.exists():
            raise FileNotFoundError(f"Missing baseline dataset: {path}")
        rows = load_operationalize_jsonl(path, dataset)
        if args.sample_count_per_dataset is not None:
            if args.sample_count_per_dataset < 1:
                raise ValueError("--sample-count-per-dataset must be positive")
            if len(rows) > args.sample_count_per_dataset:
                rows = rng.sample(rows, args.sample_count_per_dataset)
        output_rows.extend(rows)
        manifest["records"][dataset] = len(rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest_path = output.with_suffix(".manifest.json")
    manifest["output"] = str(output)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
