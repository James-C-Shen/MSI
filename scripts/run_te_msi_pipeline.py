#!/usr/bin/env python3
"""Run the boundary-validated TE-MSI end-cloud inference pipeline."""

from __future__ import annotations

import argparse
import json
import os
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
    parser.add_argument("--backbone-path", default=os.getenv("MSI_DEPENDENCY_BACKBONE_PATH", ""))
    parser.add_argument("--cloud-model-path", default=os.getenv("MSI_CLOUD_MODEL_PATH", ""))
    parser.add_argument("--local-model-path", default=os.getenv("MSI_LOCAL_MODEL_PATH", ""))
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
    parser.add_argument("--fast-tie-config-path", default=None)
    parser.add_argument("--recoverability-mode", choices=["legacy_v1", "request_aware_v2", "learned_gbt_v1"], default="request_aware_v2")
    parser.add_argument("--recoverability-total-component", choices=["legacy_proxy", "observation_absolute", "residual_over_direct", "diagnostic_only"], default="residual_over_direct")
    parser.add_argument("--local-exposure-mode", choices=["legacy_indirect_only", "boundary_aware"], default="boundary_aware")
    parser.add_argument("--recoverability-calibration-path", default=None)
    parser.add_argument("--recoverability-attacker-profile-id", default="medqa_closed_set_white_box_v1")
    parser.add_argument("--enable-exposure-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--embedding-model-path", default=os.getenv("MSI_EMBEDDING_MODEL_PATH"))
    parser.add_argument("--semantic-backend", choices=["auto", "sentence_transformers", "transformers"], default="auto")
    parser.add_argument("--semantic-device", default=os.getenv("MSI_SEMANTIC_DEVICE", "cpu"))
    parser.add_argument("--strict-real-semantic-backend", action="store_true")
    parser.add_argument("--semantic-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exposure-aggregation-level", choices=["mention", "entity"], default="entity")
    parser.add_argument("--strict-request-aware-recoverability", action="store_true")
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
        fast_tie_config_path=args.fast_tie_config_path,
        recoverability_mode=args.recoverability_mode,
        recoverability_total_component=args.recoverability_total_component,
        local_exposure_mode=args.local_exposure_mode,
        recoverability_calibration_path=args.recoverability_calibration_path,
        recoverability_attacker_profile_id=args.recoverability_attacker_profile_id,
        enable_exposure_embeddings=args.enable_exposure_embeddings,
        embedding_model_path=args.embedding_model_path,
        semantic_backend_mode=args.semantic_backend,
        semantic_device=args.semantic_device,
        strict_real_semantic_backend=args.strict_real_semantic_backend,
        semantic_local_files_only=args.semantic_local_files_only,
        exposure_aggregation_level=args.exposure_aggregation_level,
        strict_request_aware_recoverability=args.strict_request_aware_recoverability,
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
