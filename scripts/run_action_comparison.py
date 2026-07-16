#!/usr/bin/env python3
"""Run TE-MSI action policy comparison."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.pipeline.action_comparison import ActionComparisonRunner  # noqa: E402


def _parse_policy_names(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare TE-MSI action policies")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--task-type", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--backbone-path", default=os.getenv("MSI_DEPENDENCY_BACKBONE_PATH", ""))
    parser.add_argument("--cloud-model-path", default=os.getenv("MSI_CLOUD_MODEL_PATH", ""))
    parser.add_argument("--local-model-path", default=os.getenv("MSI_LOCAL_MODEL_PATH", ""))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bf16", choices=["bf16", "fp16", "fp32", "auto"])
    parser.add_argument("--domain", default="auto")
    parser.add_argument("--debug-domain", action="store_true")
    parser.add_argument("--debug-calibration", action="store_true")
    parser.add_argument("--strict-category-normalization", action="store_true")
    parser.add_argument("--max-unknown-category-rate", type=float, default=0.01)
    parser.add_argument(
        "--policies",
        default=None,
        help="Comma-separated policies; defaults to TEMSI_COMPARISON_POLICIES or all policies",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-cloud", action="store_true")
    parser.add_argument("--skip-local-refine", action="store_true")
    parser.add_argument("--run-local-refine", action="store_true")
    parser.add_argument("--request-format", choices=["minimal", "readable", "source_reconstructed"], default="minimal")
    parser.add_argument(
        "--exposure-estimator",
        choices=["fast_tie_v1", "simple", "both", "none"],
        default="both",
    )
    parser.add_argument(
        "--embedding-model-path",
        default=os.getenv("MSI_EMBEDDING_MODEL_PATH"),
    )
    parser.add_argument("--enable-exposure-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--disable-exposure-embeddings", dest="enable_exposure_embeddings", action="store_false")
    parser.add_argument("--disable-indirect-inference", action="store_true")
    parser.add_argument("--disable-joint-exposure", action="store_true")
    parser.add_argument("--disable-metadata-exposure", action="store_true")
    parser.add_argument("--recoverability-mode", choices=["legacy_v1", "request_aware_v2", "learned_gbt_v1"], default="request_aware_v2")
    parser.add_argument("--recoverability-total-component", choices=["legacy_proxy", "observation_absolute", "residual_over_direct", "diagnostic_only"], default="residual_over_direct")
    parser.add_argument("--recoverability-calibration-path")
    parser.add_argument("--recoverability-attacker-profile", default="medqa_closed_set_white_box_v1")
    parser.add_argument(
        "--semantic-backend",
        choices=["auto", "sentence_transformers", "transformers"],
        default="auto",
        help="MiniLM backend loading strategy",
    )
    parser.add_argument(
        "--semantic-device",
        default="cpu",
        help="Device for semantic embedding model",
    )
    parser.add_argument(
        "--require-real-semantic-backend",
        action="store_true",
        help="Fail if no real MiniLM embeddings are computed",
    )
    parser.add_argument("--semantic-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--local-exposure-mode", choices=["legacy_indirect_only", "boundary_aware"], default="boundary_aware")
    parser.add_argument("--exposure-aggregation-level", choices=["mention", "entity"], default="entity")
    parser.add_argument("--strict-request-aware-recoverability", action="store_true")
    parser.add_argument(
        "--semantic-max-length",
        type=int,
        default=256,
        help="Max token length for MiniLM encoding",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.run_local_refine:
        parser.error("Action comparison is cloud-only; local refinement is not supported.")
    skip_local_refine = True
    policy_names = _parse_policy_names(args.policies or os.environ.get("TEMSI_COMPARISON_POLICIES"))
    runner = ActionComparisonRunner(
        checkpoint_dir=args.checkpoint_dir,
        backbone_path=args.backbone_path,
        cloud_model_path=args.cloud_model_path,
        local_model_path=args.local_model_path,
        device=args.device,
        torch_dtype=args.torch_dtype,
        debug_domain=args.debug_domain,
        debug_calibration=args.debug_calibration,
        dry_run=args.dry_run or not args.run_cloud,
        skip_local_refine=skip_local_refine,
        run_cloud=args.run_cloud,
        request_format=args.request_format,
        exposure_estimator=args.exposure_estimator,
        embedding_model_path=args.embedding_model_path,
        enable_exposure_embeddings=args.enable_exposure_embeddings,
        enable_indirect_inference=not args.disable_indirect_inference,
        enable_joint_exposure=not args.disable_joint_exposure,
        enable_metadata_exposure=not args.disable_metadata_exposure,
        semantic_backend_mode=args.semantic_backend,
        semantic_device=args.semantic_device,
        strict_real_semantic_backend=args.require_real_semantic_backend,
        semantic_local_files_only=args.semantic_local_files_only,
        strict_category_normalization=args.strict_category_normalization,
        max_unknown_category_rate=args.max_unknown_category_rate,
        recoverability_mode=args.recoverability_mode,
        recoverability_total_component=args.recoverability_total_component,
        recoverability_calibration_path=args.recoverability_calibration_path,
        recoverability_attacker_profile=args.recoverability_attacker_profile,
        local_exposure_mode=args.local_exposure_mode,
        exposure_aggregation_level=args.exposure_aggregation_level,
        strict_request_aware_recoverability=args.strict_request_aware_recoverability,
    )
    result = runner.run(
        prompt=args.prompt,
        task_type=args.task_type,
        instruction=args.instruction,
        domain=args.domain,
        policy_names=policy_names,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        output_path = Path(args.out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
