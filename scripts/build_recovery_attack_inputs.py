#!/usr/bin/env python
"""Build gold-isolated Type-wise and Span-wise recovery attack inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from te_msi.audit.io_utils import build_recovery_dataset, read_records, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--include-type-wise", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-span-wise", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-original-control", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-retain-control", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-actions", default="local,abstract,obfuscate,retain")
    parser.add_argument("--exclude-task-goal", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-sensitive-units", type=int, default=1); parser.add_argument("--strict", action="store_true")
    parser.add_argument("--target-model", help="Override target model when legacy result rows do not record it")
    args = parser.parse_args()
    rows, input_skips = read_records(args.input, strict=args.strict)
    excluded = {"task_goal", "output_format", "instruction", "prompt_context"} if args.exclude_task_goal else set()
    attacks, gold, skipped = build_recovery_dataset(rows, include_type_wise=args.include_type_wise, include_span_wise=args.include_span_wise, include_original_control=args.include_original_control, include_retain_control=args.include_retain_control, include_actions={item.strip().lower() for item in args.include_actions.split(",") if item.strip()}, excluded_categories=excluded, min_sensitive_units=args.min_sensitive_units, target_model_override=args.target_model)
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "attack_inputs.jsonl", attacks); write_jsonl(output / "gold_annotations.jsonl", gold); write_jsonl(output / "skipped.jsonl", [*input_skips, *skipped])
    manifest = {"input": args.input, "source_rows": len(rows), "attack_inputs": len(attacks), "gold_annotations": len(gold), "skipped": len(input_skips) + len(skipped), "config": vars(args)}
    (output / "build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
