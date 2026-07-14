#!/usr/bin/env python3
"""Fit closed-set recovery temperatures from precomputed candidate logits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.recovery_calibration import calibrate_recovery_channels
from te_msi.audit.utils import stable_hash


def _rows(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--output", default="configs/recoverability_calibration_v2.json")
    parser.add_argument("--attacker-profile", default="medqa_closed_set_white_box_v1")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--min-support", type=int, default=20)
    args = parser.parse_args()
    calibration, heldout = _rows(args.calibration), _rows(args.heldout)
    artifact = calibrate_recovery_channels(
        calibration, heldout, attacker_profile_id=args.attacker_profile,
        model_revision=args.model_revision,
        dataset_hash=stable_hash({"calibration_count": len(calibration), "heldout_count": len(heldout)}),
        split_hash=stable_hash([row.get("sample_id") for row in calibration + heldout]),
        min_support=args.min_support,
    )
    artifact["created_at"] = datetime.now(timezone.utc).isoformat()
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
