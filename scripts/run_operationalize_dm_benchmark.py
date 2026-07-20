#!/usr/bin/env python
"""Run TE-MSI policies on normalized Operationalize-Data-Minimization data."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.versioning import build_runtime_fast_tie_config, load_fast_tie_config
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge, evaluate_dataset_utility
from te_msi.pipeline.action_comparison import ActionComparisonRunner, identity_visible_to_cloud
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.pipeline.model_client import OpenAIChatModelClient, cloud_thinking_extra_body
from te_msi.utility.cache import JSONLCache
from te_msi.config.env import load_project_env
from te_msi.dependency.runtime_enricher import RuntimeDependencyEnricher
from te_msi.parser.ner_llm_parser import NERLLMInformationParser
from te_msi.parser.overlap_resolution import select_allocation_units
from te_msi.schemas import Task


DEFAULT_POLICIES = [
    "operationalize_redact",
    "operationalize_abstract",
    "all_retain",
    "bootstrap",
    "privacy_first",
    "utility_first",
    "abstract_clinical",
]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _utility(
    row: dict[str, Any],
    policy_name: str,
    response: str,
    reference_response: str,
    open_judge: OperationalizeOpenUtilityJudge | None,
) -> dict[str, Any]:
    dataset = str(row.get("dataset", "")).lower()
    # The all-retain answer is the frozen reference for open-ended utility.
    # It must not be sent to the judge as a candidate before that anchor exists.
    if dataset in {"wildchat", "sharegpt"} and policy_name == "all_retain":
        return {
            "estimator": "all_retain_reference_anchor_v1",
            "task_score": 1.0,
            "reference_semantic_similarity": None,
            "gpt_judge_score": None,
            "local_utility_score": 1.0,
            "formal_utility_score": None,
            "utility_field": "local_utility_score",
            "policy_name": policy_name,
            "reference_policy": "self_all_retain_anchor",
            "gpt_judge_deferred": False,
            "evaluation": {
                "estimator": "all_retain_reference_anchor_v1",
                "dataset": dataset,
                "utility": 1.0,
                "passed": True,
                "reference_policy": "self_all_retain_anchor",
            },
        }
    evaluation = evaluate_dataset_utility(
        row,
        response,
        reference_response=reference_response,
        open_judge=open_judge,
    )
    task_score = float(evaluation["utility"])
    return {
        "estimator": evaluation["estimator"],
        "task_score": float(task_score),
        "reference_semantic_similarity": None,
        "gpt_judge_score": task_score if str(row.get("dataset", "")).lower() in {"wildchat", "sharegpt"} else None,
        "local_utility_score": float(task_score),
        "formal_utility_score": None,
        "utility_field": "local_utility_score",
        "policy_name": policy_name,
        "reference_policy": "all_retain" if reference_response else "gold_choice",
        "gpt_judge_deferred": False,
        "evaluation": evaluation,
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _build_production_parser(args: argparse.Namespace) -> NERLLMInformationParser:
    label_thresholds = {}
    if args.gliner_threshold_config:
        label_thresholds = json.loads(Path(args.gliner_threshold_config).read_text(encoding="utf-8"))
    parser = NERLLMInformationParser(
        gliner_model_name=args.gliner_model_path,
        gliner_threshold=args.gliner_threshold,
        gliner_label_thresholds=label_thresholds,
        gliner_device=args.gliner_device,
        use_llm=False,
        enable_gliner=args.enable_gliner,
        adaptive_gliner=not args.always_run_gliner,
    )
    parser.preload()
    return parser


def _parse_with_production_parser(
    row: dict[str, Any],
    iu_parser: NERLLMInformationParser,
    dependency_enricher: RuntimeDependencyEnricher,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    source_task = row["task"]
    task = Task(
        task_id=str(source_task.get("task_id", row.get("sample_id", "baseline"))),
        task_type=str(source_task.get("task_type", "general_qa")),
        instruction=str(source_task.get("instruction", row.get("instruction", "answer the user request"))),
        domain=source_task.get("domain"),
        utility_threshold=float(source_task.get("utility_threshold", 0.8)),
        metadata=dict(source_task.get("metadata") or {}),
    )
    parsed_task, parsed_units = iu_parser.parse_with_task(str(row["prompt"]), task)
    serialized_units = [
        {**unit.to_dict(), "metadata": dict(unit.metadata)}
        for unit in parsed_units
    ]
    atomic_units = select_allocation_units(serialized_units)
    parsed_task.metadata["iu_atomization"] = {
        "all_unit_count": len(serialized_units),
        "atomic_unit_count": len(atomic_units),
        "suppressed_nested_unit_count": len(serialized_units) - len(atomic_units),
    }
    units, dependency_diagnostics = dependency_enricher.enrich(
        parsed_task.to_dict(),
        str(row["prompt"]),
        atomic_units,
        dataset=str(row.get("dataset", "")).lower(),
    )
    return parsed_task.to_dict(), units, dependency_diagnostics


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--backbone-path", default="")
    parser.add_argument("--cloud-model-path", default="")
    parser.add_argument("--cloud-model", default=os.getenv("OPENAI_CLOUD_MODEL", None))
    parser.add_argument("--cloud-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--cloud-base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument(
        "--cloud-thinking-mode",
        choices=["auto", "enabled", "disabled"],
        default=os.getenv("MSI_CLOUD_THINKING_MODE", os.getenv("DEEPSEEK_THINKING_MODE", "auto")),
        help="OpenAI-compatible thinking extension; use disabled for DeepSeek V4 non-thinking mode.",
    )
    parser.add_argument("--embedding-model-path", default=os.getenv("MSI_EMBEDDING_MODEL_PATH"))
    parser.add_argument("--semantic-backend", choices=["auto", "sentence_transformers", "transformers"], default="auto")
    parser.add_argument("--semantic-device", default="cpu")
    parser.add_argument("--semantic-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-real-semantic-backend", action="store_true")
    parser.add_argument("--recoverability-mode", choices=["legacy_v1", "request_aware_v2", "learned_gbt_v1"], default="request_aware_v2")
    parser.add_argument("--recoverability-total-component", choices=["legacy_proxy", "observation_absolute", "residual_over_direct", "diagnostic_only"], default="residual_over_direct")
    parser.add_argument("--local-exposure-mode", choices=["legacy_indirect_only", "boundary_aware"], default="boundary_aware")
    parser.add_argument("--exposure-aggregation-level", choices=["mention", "entity"], default="entity")
    parser.add_argument("--strict-request-aware-recoverability", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bf16")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum tokens generated per cloud response (use 128-256 for benchmark smoke tests)",
    )
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-ids", nargs="+", default=None)
    parser.add_argument("--utility-threshold", type=float, default=None)
    parser.add_argument("--evaluate-all-retain-anchor", action="store_true")
    parser.add_argument("--run-cloud", action="store_true", help="Run the real cloud model; default is dry-run")
    parser.add_argument("--disable-semantic-embeddings", action="store_true")
    parser.add_argument("--open-utility-model", default=os.getenv("OPENAI_UTILITY_JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--utility-cache", default=None)
    parser.add_argument("--cloud-response-cache", default=None)
    parser.add_argument("--iu-source", choices=["baseline", "parser_fast"], default="baseline")
    parser.add_argument("--dependency-mode", choices=["learned_or_prior", "learned", "prior"], default=os.getenv("MSI_DEPENDENCY_MODE", "learned_or_prior"))
    parser.add_argument("--dependency-checkpoint-dir", default=os.getenv("MSI_DEPENDENCY_CHECKPOINT_DIR", "checkpoints"))
    parser.add_argument("--dependency-backbone-path", default=os.getenv("MSI_DEPENDENCY_BACKBONE_PATH", ""))
    parser.add_argument("--dependency-device", default=os.getenv("MSI_DEPENDENCY_DEVICE", "cpu"))
    parser.add_argument("--enable-gliner", action="store_true")
    parser.add_argument("--always-run-gliner", action="store_true")
    parser.add_argument("--gliner-model-path", default=os.getenv("MSI_GLINER_MODEL_PATH", "urchade/gliner_multi-v2.1"))
    parser.add_argument("--gliner-threshold", type=float, default=float(os.getenv("MSI_GLINER_THRESHOLD", "0.45")))
    parser.add_argument("--gliner-threshold-config", default=None)
    parser.add_argument("--gliner-device", default=os.getenv("MSI_GLINER_DEVICE", "auto"))
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    if args.run_cloud and not args.cloud_model and not args.cloud_model_path:
        raise ValueError("Pass --cloud-model for an OpenAI-compatible API or --cloud-model-path for a local model")

    rows = _read_jsonl(Path(args.input))
    if args.sample_ids:
        selected_ids = set(args.sample_ids)
        rows = [row for row in rows if str(row.get("sample_id")) in selected_ids]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No benchmark rows found")
    if args.utility_threshold is not None:
        if not 0.0 <= args.utility_threshold <= 1.0:
            raise ValueError("--utility-threshold must be between 0 and 1")
        for row in rows:
            row.setdefault("task", {})["utility_threshold"] = args.utility_threshold
    if args.evaluate_all_retain_anchor:
        args.policies = ["all_retain"]
    if args.iu_source == "parser_fast" and not args.embedding_model_path:
        raise ValueError("--embedding-model-path is required when --iu-source=parser_fast")
    has_open_rows = any(str(row.get("dataset", "")).lower() in {"wildchat", "sharegpt"} for row in rows)
    if args.run_cloud and has_open_rows and "all_retain" not in args.policies:
        raise ValueError("Open-ended utility evaluation requires the all_retain reference policy")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "policy_results.jsonl"
    open_judge = None
    if args.run_cloud and has_open_rows:
        api_key = os.getenv(args.api_key_env, "")
        if not api_key:
            raise ValueError(f"{args.api_key_env} is required for ShareGPT/WildChat utility evaluation")
        cache_path = Path(args.utility_cache) if args.utility_cache else output_dir / "gpt4o_utility_cache.jsonl"
        open_judge = OperationalizeOpenUtilityJudge(
            api_key=api_key,
            model=args.open_utility_model,
            base_url=os.getenv(args.base_url_env) or None,
            cache=JSONLCache(cache_path),
        )

    runner = ActionComparisonRunner(
        checkpoint_dir=args.checkpoint_dir,
        backbone_path=args.backbone_path,
        cloud_model_path=args.cloud_model_path,
        local_model_path="",
        device=args.device,
        torch_dtype=args.torch_dtype,
        dry_run=not args.run_cloud,
        run_cloud=args.run_cloud,
        skip_local_refine=True,
        request_format="source_reconstructed",
        exposure_estimator="fast_tie_v1",
        embedding_model_path=args.embedding_model_path,
        enable_exposure_embeddings=not args.disable_semantic_embeddings,
        semantic_backend_mode=args.semantic_backend,
        semantic_device=args.semantic_device,
        semantic_local_files_only=args.semantic_local_files_only,
        strict_real_semantic_backend=args.strict_real_semantic_backend,
        recoverability_mode=args.recoverability_mode,
        recoverability_total_component=args.recoverability_total_component,
        local_exposure_mode=args.local_exposure_mode,
        exposure_aggregation_level=args.exposure_aggregation_level,
        strict_request_aware_recoverability=args.strict_request_aware_recoverability,
    )
    shared_cloud_client = None
    if args.run_cloud and args.cloud_model:
        api_key = os.getenv(args.cloud_api_key_env, "")
        if not api_key:
            raise ValueError(f"{args.cloud_api_key_env} is required for --cloud-model")
        shared_cloud_client = OpenAIChatModelClient(
            api_key=api_key,
            model=args.cloud_model,
            base_url=os.getenv(args.cloud_base_url_env) or None,
            max_tokens=args.max_new_tokens,
            cache=JSONLCache(args.cloud_response_cache) if args.cloud_response_cache else None,
            extra_body=cloud_thinking_extra_body(args.cloud_thinking_mode),
        )
    elif args.run_cloud:
        shared_cloud_client = HFChatModelClient(
            args.cloud_model_path,
            device=args.device,
            torch_dtype=args.torch_dtype,
            max_new_tokens=args.max_new_tokens,
        )
    shared_fast_tie = None
    if not args.disable_semantic_embeddings or args.embedding_model_path:
        config_data = load_fast_tie_config()
        config = build_runtime_fast_tie_config(
            config_data,
            embedding_model_path=args.embedding_model_path,
            enable_semantic_embeddings=not args.disable_semantic_embeddings,
            semantic_backend_mode=args.semantic_backend,
            semantic_device=args.semantic_device,
            semantic_local_files_only=args.semantic_local_files_only,
            strict_real_semantic_backend=args.strict_real_semantic_backend,
            recoverability_mode=args.recoverability_mode,
            recoverability_total_component=args.recoverability_total_component,
            local_exposure_mode=args.local_exposure_mode,
            exposure_aggregation_level=args.exposure_aggregation_level,
            strict_request_aware_recoverability=args.strict_request_aware_recoverability,
        )
        shared_fast_tie = FastTIEEstimator(config)
    production_parser = _build_production_parser(args) if args.iu_source == "parser_fast" else None
    dependency_enricher = (
        RuntimeDependencyEnricher(
            checkpoint_dir=args.dependency_checkpoint_dir,
            backbone_path=args.dependency_backbone_path,
            device=args.dependency_device,
            mode=args.dependency_mode,
        )
        if args.iu_source == "parser_fast"
        else None
    )
    counts = defaultdict(int)
    utility_values: dict[str, list[float]] = defaultdict(list)
    exposure_values: dict[str, list[float]] = defaultdict(list)
    dataset_utility_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    dataset_exposure_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    written = 0
    failures = 0
    try:
        with output_path.open("w", encoding="utf-8") as handle:
            progress = tqdm(rows, desc="TE-MSI baselines", unit="sample", disable=args.no_progress)
            for row in progress:
                try:
                    dependency_diagnostics = None
                    if production_parser is not None and dependency_enricher is not None:
                        parsed_task, parsed_units, dependency_diagnostics = _parse_with_production_parser(
                            row, production_parser, dependency_enricher
                        )
                        parsed_input = {
                            "task": parsed_task,
                            "prompt": row["prompt"],
                            "information_units": parsed_units,
                            "dataset": row["dataset"],
                            "gold": row["gold"],
                        }
                    else:
                        parsed_input = {
                            "task": row["task"],
                            "prompt": row["prompt"],
                            "information_units": row["information_units"],
                            "dataset": row["dataset"],
                            "gold": row["gold"],
                        }
                    result = runner.run(
                        prompt=str(row["prompt"]),
                        task_type=str(row["task"]["task_type"]),
                        instruction=str(row["instruction"]),
                        domain=str(row["task"].get("domain") or "auto"),
                        policy_names=list(args.policies),
                        parsed_input=parsed_input,
                        shared_cloud_client=shared_cloud_client,
                        shared_fast_tie_estimator=shared_fast_tie,
                    )
                    by_name = {str(item["policy_name"]): item for item in result["policy_results"]}
                    reference_response = str(by_name.get("all_retain", {}).get("cloud_response", ""))
                    for policy_result in result["policy_results"]:
                        policy_name = str(policy_result["policy_name"])
                        if args.run_cloud:
                            utility = _utility(
                                row,
                                policy_name,
                                policy_result["cloud_response"],
                                reference_response,
                                open_judge,
                            )
                        else:
                            utility = {
                                "estimator": "dry_run_skipped",
                                "task_score": 0.0,
                                "local_utility_score": 0.0,
                                "formal_utility_score": None,
                                "gpt_judge_deferred": True,
                            }
                        exposure = policy_result.get("fast_tie") or {}
                        output_row = {
                            "status": "ok",
                            "sample_id": row["sample_id"],
                            "dataset": row["dataset"],
                            "prompt": row["prompt"],
                            "task": row["task"],
                            "gold": row["gold"],
                            "information_units": result.get("information_units", []),
                            "parser_information_units": result.get(
                                "parser_information_units", result.get("information_units", [])
                            ),
                            "policy_name": policy_name,
                            "allocation_policy": policy_result["allocation_policy"],
                            "cloud_observation": policy_result["cloud_observation"],
                            "minimal_cloud_request": policy_result["minimal_cloud_request"],
                            "cloud_response": policy_result["cloud_response"],
                            "final_response": policy_result["final_response"],
                            "fast_tie": exposure,
                            "request_emission_manifest": policy_result.get("request_emission_manifest", []),
                            "request_emission_consistency": policy_result.get("request_emission_consistency"),
                            "overlap_resolution": policy_result.get("overlap_resolution", {}),
                            "local_exposure_causes": policy_result.get("local_exposure_causes", []),
                            "utility": utility,
                            "identity_visible_to_cloud": identity_visible_to_cloud(policy_result),
                            "metadata": {
                                "dry_run": not args.run_cloud,
                                "gpt_judge_deferred": not args.run_cloud,
                                "baseline": "Operationalize-Data-Minimization",
                                "iu_source": args.iu_source,
                                "dependency_enrichment": dependency_diagnostics,
                                "evaluate_all_retain_anchor": args.evaluate_all_retain_anchor,
                            },
                        }
                        handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                        counts[(row["dataset"], policy_name)] += 1
                        if isinstance(utility.get("local_utility_score"), (int, float)):
                            utility_values[policy_name].append(float(utility["local_utility_score"]))
                            dataset_utility_values[(str(row["dataset"]), policy_name)].append(float(utility["local_utility_score"]))
                        if isinstance(exposure.get("total_exposure"), (int, float)):
                            exposure_values[policy_name].append(float(exposure["total_exposure"]))
                            dataset_exposure_values[(str(row["dataset"]), policy_name)].append(float(exposure["total_exposure"]))
                        written += 1
                except Exception as exc:
                    failures += 1
                    if args.strict:
                        raise
                    print(f"[WARN] {row.get('sample_id')}: {exc}", file=sys.stderr)
    finally:
        if shared_cloud_client is not None:
            shared_cloud_client.unload()

    dataset_policy_summary: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset in sorted({str(row.get("dataset")) for row in rows}):
        dataset_policy_summary[dataset] = {}
        retain_exposure = _mean(dataset_exposure_values[(dataset, "all_retain")])
        retain_utility = _mean(dataset_utility_values[(dataset, "all_retain")])
        for policy in args.policies:
            mean_exposure = _mean(dataset_exposure_values[(dataset, policy)])
            mean_utility = _mean(dataset_utility_values[(dataset, policy)])
            dataset_policy_summary[dataset][policy] = {
                "rows": len(dataset_utility_values[(dataset, policy)]),
                "mean_fast_tie": mean_exposure,
                "mean_utility": mean_utility,
                "exposure_reduction_vs_all_retain": (
                    1.0 - mean_exposure / retain_exposure
                    if mean_exposure is not None and retain_exposure not in (None, 0.0)
                    else None
                ),
                "utility_retention_vs_all_retain": (
                    mean_utility / retain_utility
                    if mean_utility is not None and retain_utility not in (None, 0.0)
                    else None
                ),
            }

    summary = {
        "input": str(args.input),
        "rows": len(rows),
        "policy_rows": written,
        "failed_samples": failures,
        "policies": list(args.policies),
        "datasets": sorted({str(row.get("dataset")) for row in rows}),
        "dry_run": not args.run_cloud,
        "gpt_judge_deferred": not args.run_cloud,
        "iu_source": args.iu_source,
        "dataset_policy_summary": dataset_policy_summary,
        "dependency_enrichment": {
            "mode": args.dependency_mode,
            "model_load_count": dependency_enricher.model_load_count if dependency_enricher is not None else 0,
            "learned_domains": sorted(dependency_enricher.learned_domains) if dependency_enricher is not None else [],
            "prior_domains": sorted(dependency_enricher.prior_domains) if dependency_enricher is not None else [],
            "fallback_reasons": dependency_enricher.fallback_reasons if dependency_enricher is not None else [],
        },
        "policy_summary": [
            {
                "policy_name": policy,
                "mean_fast_tie": _mean(exposure_values[policy]),
                "mean_local_utility": _mean(utility_values[policy]),
                "rows": len(utility_values[policy]),
            }
            for policy in args.policies
        ],
        "open_utility_judge": open_judge.diagnostics() if open_judge is not None else None,
        "cloud_backend": shared_cloud_client.diagnostics() if shared_cloud_client is not None else None,
        "semantic_backend": {
            "backend_class": type(getattr(shared_fast_tie, "semantic_backend", None)).__name__
            if shared_fast_tie is not None and getattr(shared_fast_tie, "semantic_backend", None) is not None
            else None,
            "model_load_count": int(getattr(getattr(shared_fast_tie, "semantic_backend", None), "model_load_count", 0)),
        },
    }
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "run_config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
