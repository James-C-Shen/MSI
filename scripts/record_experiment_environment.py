#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.environment_recording import collect_experiment_environment, write_environment_record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="environments/medqa_boundary_v1_environment.json")
    parser.add_argument("--freeze-output", default="environments/medqa_boundary_v1_requirements_freeze.txt")
    parser.add_argument("--model-path")
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--model-repository-id", default="urchade/gliner_multi-v2.1")
    parser.add_argument("--model-revision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype")
    parser.add_argument("--global-threshold", type=float, default=0.45)
    parser.add_argument("--threshold-config")
    args = parser.parse_args()
    thresholds = {}
    if args.threshold_config:
        with open(args.threshold_config, encoding="utf-8") as handle:
            thresholds = json.load(handle)
    record = collect_experiment_environment(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        model_repository_id=args.model_repository_id,
        model_revision=args.model_revision,
        device=args.device,
        dtype=args.dtype,
        global_threshold=args.global_threshold,
        per_label_thresholds=thresholds,
        merger_config={"overlap_components": "v1"},
        request_builder_config={"local_placeholder_style": "generic", "manifest": "v1"},
        tokenizer_warning="MDeBERTa regex compatibility warning observed; dependency versions retained pending offset validation.",
    )
    write_environment_record(record, args.output, args.freeze_output)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
