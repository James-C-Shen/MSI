#!/usr/bin/env python3
"""Apply a frozen Temperature artifact to compact Teacher shards."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.compact_teacher_store import (
    validate_calibrated_label_shard,
    teacher_done_paths,
    write_calibrated_label_shard,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition-root", required=True)
    parser.add_argument("--temperature-artifact", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = Path(args.partition_root)
    artifact = json.loads(Path(args.temperature_artifact).read_text(encoding="utf-8"))
    written = skipped = 0
    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for teacher_done in teacher_done_paths(dataset_dir):
            shard_id = int(teacher_done.name.split("_")[1].split(".")[0])
            label_done = dataset_dir / f"shard_{shard_id:06d}.labels.done.json"
            if args.resume and label_done.is_file():
                validation = validate_calibrated_label_shard(
                    dataset_dir,
                    shard_id,
                    temperature_artifact_hash=artifact.get("artifact_hash"),
                )
                if validation["valid"]:
                    skipped += 1; continue
                raise SystemExit(f"Existing label shard is incompatible: {label_done}: {validation['failures']}")
            write_calibrated_label_shard(dataset_dir, shard_id=shard_id, temperature_artifact=artifact)
            written += 1
    print(json.dumps({"written_shards": written, "skipped_shards": skipped}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
