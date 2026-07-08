#!/usr/bin/env python3
"""TE-MSI Pipeline CLI: run the full end-to-end TE-MSI inference pipeline.

Usage::

    # Dry-run (no models loaded)
    python scripts/run_te_msi_pipeline.py \\
        --prompt "My name is John Smith. A 65-year-old man..." \\
        --task-type medical_diagnosis \\
        --instruction "What is the likely diagnosis?" \\
        --checkpoint-dir checkpoints \\
        --backbone-path /home/shenchenxi/models/all-MiniLM-L6-v2 \\
        --device cuda \\
        --debug-domain \\
        --debug-calibration \\
        --dry-run

    # Full run with cloud + local models
    python scripts/run_te_msi_pipeline.py \\
        --prompt "My name is John Smith. A 65-year-old man..." \\
        --task-type medical_diagnosis \\
        --instruction "What is the likely diagnosis?" \\
        --checkpoint-dir checkpoints \\
        --backbone-path /home/shenchenxi/models/all-MiniLM-L6-v2 \\
        --cloud-model-path /home/shenchenxi/models/Meta-Llama-3-8B-Instruct \\
        --local-model-path /home/shenchenxi/models/Qwen2.5-7B-Instruct \\
        --device cuda \\
        --debug-domain \\
        --debug-calibration
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is importable
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.pipeline.te_msi_pipeline import TEMSIPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TE-MSI end-to-end inference pipeline"
    )
    # Required
    parser.add_argument("--prompt", required=True, help="Raw user prompt")
    parser.add_argument("--task-type", required=True, help="Task type label")
    parser.add_argument(
        "--instruction", required=True, help="Task instruction"
    )

    # Checkpoints & backbone
    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints",
        help="Root directory for domain checkpoints",
    )
    parser.add_argument(
        "--backbone-path",
        default="/home/shenchenxi/models/all-MiniLM-L6-v2",
        help="Local path or HuggingFace name of the encoder backbone",
    )

    # Model paths
    parser.add_argument(
        "--cloud-model-path",
        default="/home/shenchenxi/models/Meta-Llama-3-8B-Instruct",
        help="Path to cloud LLM (Llama 3 8B Instruct)",
    )
    parser.add_argument(
        "--local-model-path",
        default="/home/shenchenxi/models/Qwen2.5-7B-Instruct",
        help="Path to local refiner LLM (Qwen 2.5 7B Instruct)",
    )

    # Device / dtype
    parser.add_argument(
        "--device", default="cuda", help="Device (cpu, cuda)"
    )
    parser.add_argument(
        "--torch-dtype",
        default="bf16",
        choices=["bf16", "fp16", "float16", "fp32", "float32"],
        help="Torch dtype for model loading",
    )

    # Pipeline control
    parser.add_argument(
        "--utility-threshold",
        type=float,
        default=0.8,
        help="Minimum utility threshold for constraint satisfaction",
    )
    parser.add_argument(
        "--domain",
        default="auto",
        help="Domain override: auto, travel, or medical",
    )

    # Debug
    parser.add_argument(
        "--debug-domain",
        action="store_true",
        help="Print domain routing details to stderr",
    )
    parser.add_argument(
        "--debug-calibration",
        action="store_true",
        help="Include calibration debug fields per IU",
    )

    # Dry-run / skip
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline without loading Llama/Qwen models",
    )
    parser.add_argument(
        "--skip-local-refine",
        action="store_true",
        help="Skip local refinement; use cloud response as final answer",
    )

    # Output
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to save JSON output",
    )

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
    )

    result = pipeline.run(
        prompt=args.prompt,
        task_type=args.task_type,
        instruction=args.instruction,
        domain=args.domain,
    )

    output = result.to_dict()

    # Print to stdout
    print(json.dumps(output, ensure_ascii=False, indent=2))

    # Optionally save to file
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2))
        print(f"Output saved to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
