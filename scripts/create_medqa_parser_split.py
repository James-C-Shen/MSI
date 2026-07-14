#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.parser.calibration import stable_calibration_split


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="outputs/medqa_parser_calibration")
    parser.add_argument("--ratio", type=float, default=0.6)
    parser.add_argument("--seed", default="medqa-boundary-v1")
    args = parser.parse_args()
    source = Path(args.input)
    data = source.read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    sample_ids = [str(row.get("sample_id", row.get("id", index))) for index, row in enumerate(rows)]
    split = stable_calibration_split(sample_ids, calibration_ratio=args.ratio, seed=args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        **split, "seed": args.seed, "calibration_ratio": args.ratio,
        "split_method": "sha256(seed\\0sample_id)_cutoff_v1", "dataset_path": str(source),
        "dataset_sha256": hashlib.sha256(data).hexdigest(), "sample_count": len(sample_ids),
    }
    (output / "split.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "calibration_ids.txt").write_text("\n".join(split["calibration"]) + "\n", encoding="utf-8")
    (output / "heldout_ids.txt").write_text("\n".join(split["heldout"]) + "\n", encoding="utf-8")
    print(json.dumps({"calibration": len(split["calibration"]), "heldout": len(split["heldout"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
