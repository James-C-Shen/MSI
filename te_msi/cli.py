"""Official command-line entry point for one TE-MSI inference request."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from te_msi.config.env import load_project_env
from te_msi.pipeline.te_msi_pipeline import TEMSIPipeline


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in {None, ""} else default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="te-msi-infer",
        description="Run one production TE-MSI end-to-end inference request.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="Raw user prompt")
    source.add_argument("--prompt-file", help="UTF-8 file containing the raw user prompt")
    parser.add_argument("--task-type", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--domain", default="auto")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument(
        "--backbone-path",
        default=_env("MSI_DEPENDENCY_BACKBONE_PATH", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    parser.add_argument("--cloud-backend", choices=["openai", "hf"], default=_env("MSI_CLOUD_BACKEND", "openai"))
    parser.add_argument("--cloud-model-path", default=_env("MSI_CLOUD_MODEL_PATH"))
    parser.add_argument("--cloud-model", default=_env("MSI_CLOUD_MODEL", "gpt-4.1-nano"))
    parser.add_argument("--cloud-api-key-env", default=_env("MSI_CLOUD_API_KEY_ENV", "OPENAI_API_KEY"))
    parser.add_argument("--cloud-base-url", default=_env("MSI_CLOUD_BASE_URL", _env("OPENAI_BASE_URL")))
    parser.add_argument("--cloud-response-cache", default=_env("MSI_CLOUD_RESPONSE_CACHE"))
    parser.add_argument("--cloud-thinking-mode", choices=["auto", "enabled", "disabled"], default=_env("MSI_CLOUD_THINKING_MODE", "auto"))
    parser.add_argument("--cloud-thinking-parameter", choices=["thinking", "enable_thinking"], default=_env("MSI_CLOUD_THINKING_PARAMETER", "thinking"))
    parser.add_argument("--cloud-max-tokens", type=int, default=int(_env("MSI_CLOUD_MAX_TOKENS", "256")))
    parser.add_argument("--cloud-temperature", type=float, default=float(_env("MSI_CLOUD_TEMPERATURE", "0")))
    parser.add_argument("--cloud-timeout", type=float, default=float(_env("MSI_CLOUD_TIMEOUT", "180")))
    parser.add_argument("--cloud-max-retries", type=int, default=int(_env("MSI_CLOUD_MAX_RETRIES", "2")))
    parser.add_argument("--cloud-enforce-model-identity", action=argparse.BooleanOptionalAction, default=_env("MSI_CLOUD_ENFORCE_MODEL_IDENTITY", "false").lower() in {"1", "true", "yes", "on"})
    parser.add_argument("--local-model-path", default=_env("MSI_LOCAL_MODEL_PATH"))
    parser.add_argument("--device", default=_env("MSI_DEVICE", "cuda"))
    parser.add_argument("--torch-dtype", choices=["bf16", "fp16", "fp32"], default=_env("MSI_TORCH_DTYPE", "bf16"))
    parser.add_argument("--local-max-new-tokens", type=int, default=int(_env("MSI_LOCAL_MAX_NEW_TOKENS", "512")))
    parser.add_argument("--cloud-max-new-tokens", type=int, default=int(_env("MSI_CLOUD_MAX_NEW_TOKENS", "512")))
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=_env("MSI_LOAD_IN_4BIT", "false").lower() in {"1", "true", "yes", "on"})
    parser.add_argument("--utility-threshold", type=float, default=float(_env("MSI_UTILITY_THRESHOLD", "0.8")))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Check local pipeline without LLM calls")
    mode.add_argument("--evaluation", type=Path, help="JSON with dataset and gold or reference_response")
    parser.add_argument("--allow-external-judge", action="store_true",
                        help="Send original prompt, reference and refined answers to the evaluator")
    parser.add_argument("--max-evaluations", type=int, default=16)
    parser.add_argument("--fast-tie-config-path", default=_env("MSI_FAST_TIE_CONFIG_PATH"))
    parser.add_argument("--recoverability-mode", choices=["legacy_v1", "request_aware_v2", "learned_gbt_v1"], default=_env("MSI_RECOVERABILITY_MODE", "request_aware_v2"))
    parser.add_argument("--recoverability-total-component", choices=["legacy_proxy", "observation_absolute", "residual_over_direct", "diagnostic_only"], default=_env("MSI_RECOVERABILITY_TOTAL_COMPONENT", "residual_over_direct"))
    parser.add_argument("--local-exposure-mode", choices=["legacy_indirect_only", "boundary_aware"], default=_env("MSI_LOCAL_EXPOSURE_MODE", "boundary_aware"))
    parser.add_argument("--recoverability-calibration-path", default=_env("MSI_RECOVERABILITY_CALIBRATION_PATH"))
    parser.add_argument("--recoverability-attacker-profile-id", default=_env("MSI_RECOVERABILITY_ATTACKER_PROFILE_ID", "medqa_closed_set_white_box_v1"))
    parser.add_argument("--enable-exposure-embeddings", action=argparse.BooleanOptionalAction, default=_env("MSI_ENABLE_EXPOSURE_EMBEDDINGS", "true").lower() in {"1", "true", "yes", "on"})
    parser.add_argument("--embedding-model-path", default=_env("MSI_EMBEDDING_MODEL_PATH"))
    parser.add_argument("--semantic-backend", choices=["auto", "sentence_transformers", "transformers"], default=_env("MSI_SEMANTIC_BACKEND", "auto"))
    parser.add_argument("--semantic-device", default=_env("MSI_SEMANTIC_DEVICE", "cpu"))
    parser.add_argument("--strict-real-semantic-backend", action="store_true")
    parser.add_argument("--semantic-local-files-only", action=argparse.BooleanOptionalAction, default=_env("MSI_SEMANTIC_LOCAL_FILES_ONLY", "true").lower() in {"1", "true", "yes", "on"})
    parser.add_argument("--exposure-aggregation-level", choices=["mention", "entity"], default=_env("MSI_EXPOSURE_AGGREGATION_LEVEL", "entity"))
    parser.add_argument("--strict-request-aware-recoverability", action="store_true")
    parser.add_argument("--strict-category-normalization", action="store_true")
    parser.add_argument("--max-unknown-category-rate", type=float, default=float(_env("MSI_MAX_UNKNOWN_CATEGORY_RATE", "0.01")))
    parser.add_argument("--output", "--out", dest="output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_project_env()
    args = build_parser().parse_args(argv)
    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    assert prompt is not None

    pipeline = TEMSIPipeline(
        checkpoint_dir=args.checkpoint_dir,
        backbone_path=args.backbone_path,
        cloud_model_path=args.cloud_model_path or "",
        local_model_path=args.local_model_path or "",
        device=args.device,
        torch_dtype=args.torch_dtype,
        utility_threshold=args.utility_threshold,
        dry_run=args.dry_run,
        max_evaluations=args.max_evaluations,
        strict_category_normalization=args.strict_category_normalization,
        max_unknown_category_rate=args.max_unknown_category_rate,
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
        cloud_backend=args.cloud_backend,
        cloud_model=args.cloud_model,
        cloud_api_key_env=args.cloud_api_key_env,
        cloud_base_url=args.cloud_base_url,
        cloud_response_cache=args.cloud_response_cache,
        cloud_thinking_mode=args.cloud_thinking_mode,
        cloud_thinking_parameter=args.cloud_thinking_parameter,
        cloud_max_tokens=args.cloud_max_tokens,
        cloud_temperature=args.cloud_temperature,
        cloud_timeout=args.cloud_timeout,
        cloud_max_retries=args.cloud_max_retries,
        cloud_enforce_model_identity=args.cloud_enforce_model_identity,
        cloud_max_new_tokens=args.cloud_max_new_tokens,
        local_max_new_tokens=args.local_max_new_tokens,
        load_in_4bit=args.load_in_4bit,
    )
    result = pipeline.run(
        prompt=prompt,
        task_type=args.task_type,
        instruction=args.instruction,
        domain=args.domain,
        evaluation=json.loads(args.evaluation.read_text(encoding="utf-8")) if args.evaluation else None,
        allow_external_judge=args.allow_external_judge,
    ).to_dict()
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0
