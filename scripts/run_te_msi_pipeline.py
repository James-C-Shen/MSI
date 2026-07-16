#!/usr/bin/env python3
"""Run the boundary-validated TE-MSI end-cloud inference pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.pipeline.te_msi_pipeline import TEMSIPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the boundary-validated TE-MSI pipeline")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--task-type", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--backbone-path", default="/home/shenchenxi/models/all-MiniLM-L6-v2")
    parser.add_argument("--cloud-model-path", default="/home/shenchenxi/models/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--local-model-path", default="/home/shenchenxi/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--utility-threshold", type=float, default=0.8)
    parser.add_argument("--domain", default="auto")
    parser.add_argument("--debug-domain", action="store_true")
    parser.add_argument("--debug-calibration", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-local-refine", action="store_true")
    parser.add_argument(
        "--action-search",
        choices=["bootstrap", "operationalize_pq"],
        default="bootstrap",
        help="Action allocation algorithm; operationalize_pq ports the baseline priority-queue search",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    pipeline = TEMSIPipeline(
        checkpoint_dir=args.checkpoint_dir,
        backbone_path=args.backbone_path,
        cloud_model_path=args.cloud_model_path,
        local_model_path=args.local_model_path,
        device=args.device,
        torch_dtype=args.torch_dtype,
        utility_threshold=args.utility_threshold,
        debug_domain=args.debug_domain,
        debug_calibration=args.debug_calibration,
        dry_run=args.dry_run,
        skip_local_refine=args.skip_local_refine,
        action_search_algorithm=args.action_search,
    )
    result = pipeline.run(
        prompt=args.prompt,
        task_type=args.task_type,
        instruction=args.instruction,
        domain=args.domain,
    ).to_dict()
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
