#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.data.pri_ddxplus_nlice import DATASET_ID, DEFAULT_FILENAME, prepare_benchmark_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Pri-Ddxplus_NLICE benchmark JSONL")
    parser.add_argument("--local-source-file")
    parser.add_argument("--repo-id", default=DATASET_ID)
    parser.add_argument("--filename", default=DEFAULT_FILENAME)
    parser.add_argument("--revision")
    parser.add_argument("--cache-dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--identity-augmentation-ratio", type=float, default=0.25)
    args = parser.parse_args()
    if args.local_source_file:
        source = args.local_source_file
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise SystemExit("Install huggingface_hub or pass --local-source-file") from exc
        source = hf_hub_download(
            repo_id=args.repo_id,
            filename=args.filename,
            repo_type="dataset",
            revision=args.revision,
            cache_dir=args.cache_dir,
        )
    samples, manifest = prepare_benchmark_samples(
        source,
        sample_count=args.sample_count,
        seed=args.seed,
        identity_augmentation_ratio=args.identity_augmentation_ratio,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    manifest_path = Path(args.manifest) if args.manifest else output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "manifest": str(manifest_path), **manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
