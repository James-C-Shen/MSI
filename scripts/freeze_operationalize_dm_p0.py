#!/usr/bin/env python
"""Freeze an auditable Operationalize-DM P0 sample and its IU annotations.

The output is the sole input to every P0 method.  Each selected row retains
the upstream PII annotations in ``information_units`` and is paired with a
content hash, making accidental re-sampling or per-method parsing visible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.baseline.operationalize_dm import (  # noqa: E402
    DATASET_FILENAMES,
    DATASET_SPECS,
    load_operationalize_jsonl,
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _deduplicate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one deterministic row per sample ID and reject conflicting IDs."""
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if not sample_id:
            raise ValueError("Normalized row is missing sample_id")
        previous = by_id.get(sample_id)
        if previous is not None and _sha256(previous) != _sha256(row):
            raise ValueError(f"Conflicting rows share sample_id={sample_id!r}")
        by_id[sample_id] = row
    return [by_id[key] for key in sorted(by_id)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, help="Upstream Prefiltered datasets directory")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASET_SPECS), default=sorted(DATASET_SPECS))
    parser.add_argument("--sample-count-per-dataset", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--run-name", default="p0_four_dataset")
    args = parser.parse_args()
    if args.sample_count_per_dataset < 1:
        raise ValueError("--sample-count-per-dataset must be positive")

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    selected_rows: list[dict[str, Any]] = []
    manifest_datasets: dict[str, Any] = {}
    iu_rows: list[dict[str, Any]] = []

    for dataset in args.datasets:
        source_path = dataset_root / DATASET_FILENAMES[dataset]
        if not source_path.exists():
            raise FileNotFoundError(f"Missing baseline dataset: {source_path}")
        source_rows = _deduplicate_rows(load_operationalize_jsonl(source_path, dataset))
        if len(source_rows) < args.sample_count_per_dataset:
            raise ValueError(
                f"{dataset} has only {len(source_rows)} rows; requested {args.sample_count_per_dataset}"
            )
        chosen = rng.sample(source_rows, args.sample_count_per_dataset)
        chosen.sort(key=lambda row: str(row["sample_id"]))
        frozen_rows: list[dict[str, Any]] = []
        for row in chosen:
            frozen = dict(row)
            frozen["p0_frozen"] = {
                "run_name": args.run_name,
                "seed": args.seed,
                "iu_source": "upstream_baseline_annotations",
                "source_row_sha256": _sha256(row),
            }
            frozen_rows.append(frozen)
            iu_rows.append({
                "sample_id": frozen["sample_id"],
                "dataset": dataset,
                "information_units": frozen.get("information_units", []),
                "information_units_sha256": _sha256(frozen.get("information_units", [])),
            })
        selected_rows.extend(frozen_rows)
        manifest_datasets[dataset] = {
            "source": str(source_path),
            "source_rows": len(source_rows),
            "selected_rows": len(frozen_rows),
            "sample_ids": [str(row["sample_id"]) for row in frozen_rows],
            "selected_rows_sha256": _sha256(frozen_rows),
        }

    rows_path = output_dir / "frozen_samples.jsonl"
    iu_path = output_dir / "frozen_information_units.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in selected_rows:
            handle.write(_canonical_json(row) + "\n")
    with iu_path.open("w", encoding="utf-8") as handle:
        for row in iu_rows:
            handle.write(_canonical_json(row) + "\n")
    manifest = {
        "schema_version": "operationalize_dm_p0_frozen_v1",
        "run_name": args.run_name,
        "seed": args.seed,
        "iu_source": "upstream_baseline_annotations",
        "datasets": manifest_datasets,
        "records": len(selected_rows),
        "dataset_counts": dict(sorted(Counter(str(row["dataset"]) for row in selected_rows).items())),
        "frozen_samples": str(rows_path),
        "frozen_samples_sha256": _sha256(selected_rows),
        "frozen_information_units": str(iu_path),
        "frozen_information_units_sha256": _sha256(iu_rows),
    }
    manifest_path = output_dir / "freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
