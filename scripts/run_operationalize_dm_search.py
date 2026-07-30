#!/usr/bin/env python
"""Run real Fast-TIE-prioritized action search on Operationalize datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.msi_representation import materialize_msi_representation
from te_msi.allocation.schemas import AllocationPolicy, MSISearchOutcome
from te_msi.allocation.searcher import OperationalizePriorityQueueSearcher
from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.candidate_pools import CandidatePoolBuilder
from te_msi.audit.config import load_audit_config
from te_msi.audit.audit_tie import AuditTIEEstimator
from te_msi.audit.logprob_scorer import CandidateLogProbScorer
from te_msi.audit.reranker import AuditTIEReranker
from te_msi.baseline.operationalize_search import (
    CloudSearchUtilityEstimator,
    FastTIESearchExposureEstimator,
    build_all_retain_boundary,
    build_all_retain_reference,
)
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.versioning import build_runtime_fast_tie_config, load_fast_tie_config
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.pipeline.model_client import OpenAIChatModelClient, cloud_thinking_extra_body
from te_msi.pipeline.request_emission import RequestArtifactValidationError
from te_msi.pipeline.result_fusion import fuse_with_local_model
from te_msi.parser.ner_llm_parser import NERLLMInformationParser
from te_msi.parser.entity_grouping import assign_entity_groups, expand_repeated_mentions
from te_msi.parser.overlap_resolution import annotate_nested_hierarchy, select_allocation_units
from te_msi.schemas import Task
from te_msi.utility.cache import JSONLCache
from te_msi.baseline.paired_protocol import ReferenceResponseStore, load_frozen_rows
from te_msi.config.env import env_bool, env_float, env_int, load_project_env
from te_msi.dependency.runtime_enricher import RuntimeDependencyEnricher


OPEN_DATASETS = {"wildchat", "sharegpt"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _utility_feasible_recall(results: list[dict[str, Any]]) -> float | None:
    oracle_feasible = [
        (result.get("search") or {}).get("optimality", {})
        for result in results
        if (result.get("search") or {}).get("optimality", {}).get("complete")
        and (result.get("search") or {}).get("optimality", {}).get("optimal_feasible")
    ]
    if not oracle_feasible:
        return None
    return sum(bool(item.get("heuristic_feasible")) for item in oracle_feasible) / len(oracle_feasible)


def _audit_attacker_diagnostics(audit_reranker: AuditTIEReranker | None) -> dict[str, Any] | None:
    if audit_reranker is None:
        return None
    diagnostics = dict(audit_reranker.estimator.scorer.diagnostics())
    cache = getattr(audit_reranker.estimator, "cache", None)
    diagnostics["cache"] = cache.diagnostics() if cache is not None else None
    return diagnostics


def _build_parser(args: argparse.Namespace) -> NERLLMInformationParser:
    parser = NERLLMInformationParser(
        gliner_model_name=args.gliner_model_path,
        gliner_threshold=args.gliner_threshold,
        gliner_device=args.gliner_device,
        use_llm=False,
        enable_gliner=args.enable_gliner,
        adaptive_gliner=not bool(getattr(args, "always_run_gliner", False)),
    )
    parser.preload()
    return parser


def _parse_row_units(
    row: dict[str, Any],
    iu_parser: NERLLMInformationParser,
    *,
    include_non_atomic: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source_task = row["task"]
    task = Task(
        task_id=str(source_task.get("task_id", row.get("sample_id", "search"))),
        task_type=str(source_task.get("task_type", "general_qa")),
        instruction=str(source_task.get("instruction", row.get("instruction", "answer the user request"))),
        domain=source_task.get("domain"),
        utility_threshold=float(source_task.get("utility_threshold", 0.8)),
        metadata={**dict(source_task.get("metadata") or {}), "iu_source": "te_msi_parser"},
    )
    parsed_task, parsed_units = iu_parser.parse_with_task(str(row["prompt"]), task)
    serialized_units = []
    for unit in parsed_units:
        payload = unit.to_dict()
        payload["metadata"] = dict(unit.metadata)
        serialized_units.append(payload)
    serialized_units = expand_repeated_mentions(serialized_units, str(row["prompt"]))
    # Synthetic repeated mentions have new source spans, so hierarchy and
    # crossing eligibility must be recomputed before allocation selection.
    annotate_nested_hierarchy(serialized_units)
    assign_entity_groups(
        serialized_units,
        domain=parsed_task.domain,
        task_type=parsed_task.task_type,
    )
    all_unit_count = len(serialized_units)
    atomic_units = select_allocation_units(serialized_units)
    parsed_task.metadata["iu_atomization"] = {
        "all_unit_count": all_unit_count,
        "atomic_unit_count": len(atomic_units),
        "suppressed_nested_unit_count": all_unit_count - len(atomic_units),
    }
    return parsed_task.to_dict(), serialized_units if include_non_atomic else atomic_units


def _refine_reference(
    local_client: HFChatModelClient | None,
    row: dict[str, Any],
    policy: Any,
    cloud_response: str,
    units: list[dict[str, Any]],
    task: dict[str, Any],
    dataset: str,
    options: list[Any],
) -> str:
    if local_client is None:
        return cloud_response
    return fuse_with_local_model(
        local_model_client=local_client,
        original_prompt=str(row["prompt"]),
        task=task,
        information_units=units,
        allocation_policy=policy,
        cloud_response=cloud_response,
        dataset=dataset,
        options=options,
    )


def _build_audit_reranker(
    args: argparse.Namespace,
    output_dir: Path,
    local_client: HFChatModelClient | None,
) -> AuditTIEReranker | None:
    if args.audit_top_k <= 0:
        return None
    config = load_audit_config()
    pool = CandidatePoolBuilder.load(args.audit_candidate_pools)
    attacker = config["attacker"]
    shared_model = None
    shared_tokenizer = None
    if (
        local_client is not None
        and Path(local_client.model_path).resolve() == Path(args.audit_attacker_model_path).resolve()
        and local_client.model is not None
        and local_client.tokenizer is not None
        and str(local_client.device) == str(args.audit_attacker_device)
    ):
        # The local refinement model and the Audit-TIE attacker are often the
        # same Qwen checkpoint. Reuse the loaded weights to avoid a second GPU
        # copy during the two-stage pipeline.
        shared_model = local_client.model
        shared_tokenizer = local_client.tokenizer
    scorer = CandidateLogProbScorer(
        args.audit_attacker_model_path,
        device=args.audit_attacker_device,
        dtype=args.audit_attacker_dtype,
        batch_size=(
            int(args.audit_batch_size)
            if args.audit_batch_size is not None
            else int(attacker["batch_size"])
        ),
        max_prompt_length=int(attacker["max_prompt_length"]),
        max_candidate_tokens=int(attacker["max_candidate_tokens"]),
        temperature=float(attacker["candidate_temperature"]),
        model=shared_model,
        tokenizer=shared_tokenizer,
    )
    if shared_model is not None:
        scorer.model_load_count = max(1, int(local_client.model_load_count))
    audit_cache = args.audit_cache or str(output_dir / "audit_tie_cache.jsonl")
    estimator = AuditTIEEstimator(
        attacker_model_path=args.audit_attacker_model_path,
        candidate_pool=pool,
        scorer=scorer,
        cache=AttackCache(audit_cache),
        config=config,
        mode=args.audit_mode,
        posterior_source=args.audit_posterior_source,
        include_candidate_scores=args.audit_include_candidate_scores,
        minimum_attack_coverage=args.audit_minimum_attack_coverage,
    )
    return AuditTIEReranker(estimator, strict=args.audit_mode == "strict")


def main() -> None:
    run_started = time.perf_counter()
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cloud-model", default=os.getenv("OPENAI_CLOUD_MODEL", "gpt-4.1-nano"))
    parser.add_argument("--cloud-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--cloud-base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument(
        "--cloud-thinking-mode",
        choices=["auto", "enabled", "disabled"],
        default=os.getenv("MSI_CLOUD_THINKING_MODE", os.getenv("DEEPSEEK_THINKING_MODE", "auto")),
        help="OpenAI-compatible thinking extension; use disabled for DeepSeek V4 non-thinking mode.",
    )
    parser.add_argument("--embedding-model-path", default=os.getenv("MSI_EMBEDDING_MODEL_PATH", ""))
    parser.add_argument("--semantic-backend", choices=["auto", "sentence_transformers", "transformers"], default=os.getenv("MSI_SEMANTIC_BACKEND", "auto"))
    parser.add_argument("--semantic-device", default=os.getenv("MSI_SEMANTIC_DEVICE", "cpu"))
    parser.add_argument("--semantic-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-real-semantic-backend", action="store_true")
    parser.add_argument("--recoverability-mode", choices=["legacy_v1", "request_aware_v2", "learned_gbt_v1"], default="request_aware_v2")
    parser.add_argument("--recoverability-total-component", choices=["legacy_proxy", "observation_absolute", "residual_over_direct", "diagnostic_only"], default="residual_over_direct")
    parser.add_argument("--recoverability-gbt-artifact-path", default=None)
    parser.add_argument("--recoverability-gbt-candidate-universe-path", default=None)
    parser.add_argument("--recoverability-gbt-fallback", choices=["error", "hierarchical_calibration", "legacy_v1"], default="error")
    parser.add_argument("--local-exposure-mode", choices=["legacy_indirect_only", "boundary_aware"], default="boundary_aware")
    parser.add_argument("--exposure-aggregation-level", choices=["mention", "entity"], default="entity")
    parser.add_argument("--strict-request-aware-recoverability", action="store_true")
    parser.add_argument("--local-model-path", default=os.getenv("MSI_LOCAL_MODEL_PATH", ""))
    parser.add_argument("--device", default=os.getenv("MSI_DEVICE", "cuda"))
    parser.add_argument("--torch-dtype", default=os.getenv("MSI_TORCH_DTYPE", "bf16"))
    parser.add_argument("--max-new-tokens", type=int, default=env_int("MSI_MAX_NEW_TOKENS", 64))
    parser.add_argument("--max-evaluations", type=int, default=env_int("MSI_MAX_EVALUATIONS", 0), help="0 means unlimited state evaluations")
    parser.add_argument(
        "--neighbor-mode",
        choices=["ordered_forward", "all_actions"],
        default="ordered_forward",
        help="Generate only the next expansion action (default) or every other valid action",
    )
    parser.add_argument(
        "--initial-action-strategy",
        choices=["heuristic", "local_first"],
        default="heuristic",
        help="Use the historical heuristic initial state (default) or seed every eligible IU as local",
    )
    parser.add_argument(
        "--max-generated-states",
        type=int,
        default=env_int("MSI_MAX_GENERATED_STATES", 512),
        help=(
            "Hard limit on unique action maps attempted at the cloud boundary "
            "(including boundary-invalid states); set MSI_MAX_GENERATED_STATES "
            "or pass the flag to override"
        ),
    )
    parser.add_argument(
        "--evaluate-all-retain-anchor",
        action="store_true",
        help="Evaluate all-retain utility after search as a feasibility diagnostic",
    )
    parser.add_argument("--optimality-check-max-units", type=int, default=0, help="Enumerate action states for rows with at most this many IUs; 0 disables")
    parser.add_argument("--optimality-max-states", type=int, default=256)
    parser.add_argument("--utility-threshold", type=float, default=env_float("MSI_UTILITY_THRESHOLD", 0.8))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--open-utility-model", default=os.getenv("OPENAI_UTILITY_JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--utility-cache", default=None)
    parser.add_argument(
        "--search-utility-cache",
        default=None,
        help="Persistent cache for complete per-state utility estimates",
    )
    parser.add_argument("--cloud-response-cache", default=None)
    parser.add_argument(
        "--reference-response-cache",
        default=None,
        help=(
            "Replay sample-ID keyed All-Retain responses generated from the same frozen input. "
            "When set, every input row must have a matching record and no reference cloud call is made."
        ),
    )
    parser.add_argument("--run-local-refine", action="store_true")
    parser.add_argument(
        "--failure-aware-repair",
        action="store_true",
        help="Refine only candidates whose cloud answer fails the utility threshold",
    )
    parser.add_argument(
        "--phase2-refine-min-redact-rate",
        type=float,
        default=0.0,
        help="Minimum REDACT-equivalent (local or obfuscate) rate required for repair",
    )
    parser.add_argument(
        "--max-phase2-refiner-calls-per-item",
        type=int,
        default=0,
        help="Maximum failure-aware refiner calls per item; 0 means unlimited",
    )
    parser.add_argument(
        "--audit-top-k",
        type=int,
        default=0,
        help="Audit and rerank this many Fast-TIE-feasible candidates; 0 keeps the legacy first-feasible behavior",
    )
    parser.add_argument("--audit-candidate-pools", default=None)
    parser.add_argument("--audit-attacker-model-path", default=None)
    parser.add_argument("--audit-attacker-device", default="cuda")
    parser.add_argument("--audit-attacker-dtype", default="bf16")
    parser.add_argument(
        "--audit-batch-size",
        type=int,
        default=None,
        help="Override the Audit-TIE attacker candidate-scoring batch size",
    )
    parser.add_argument("--audit-mode", choices=["strict", "hybrid"], default="strict")
    parser.add_argument(
        "--audit-posterior-source",
        choices=["request", "request_response", "minimal_cloud_request"],
        default="request",
    )
    parser.add_argument("--audit-cache", default=None)
    parser.add_argument("--audit-minimum-attack-coverage", type=float, default=None)
    parser.add_argument("--audit-include-candidate-scores", action="store_true")
    parser.add_argument("--dependency-mode", choices=["learned_or_prior", "learned", "prior"], default=os.getenv("MSI_DEPENDENCY_MODE", "learned_or_prior"))
    parser.add_argument("--dependency-checkpoint-dir", default=os.getenv("MSI_DEPENDENCY_CHECKPOINT_DIR", "checkpoints"))
    parser.add_argument("--dependency-backbone-path", default=os.getenv("MSI_DEPENDENCY_BACKBONE_PATH", ""))
    parser.add_argument("--dependency-device", default=os.getenv("MSI_DEPENDENCY_DEVICE", "cpu"))
    parser.add_argument("--iu-source", choices=["parser_fast", "baseline"], default=os.getenv("MSI_IU_SOURCE", "parser_fast"))
    parser.add_argument("--enable-gliner", action="store_true", default=env_bool("MSI_ENABLE_GLINER"))
    parser.add_argument(
        "--always-run-gliner",
        action="store_true",
        default=env_bool("MSI_ALWAYS_RUN_GLINER"),
        help="Disable adaptive rule-coverage skipping and invoke GLiNER for every eligible prompt",
    )
    parser.add_argument("--gliner-model-path", default=os.getenv("MSI_GLINER_MODEL_PATH", "urchade/gliner_multi-v2.1"))
    parser.add_argument("--gliner-threshold", type=float, default=env_float("MSI_GLINER_THRESHOLD", 0.45))
    parser.add_argument("--gliner-device", default=os.getenv("MSI_GLINER_DEVICE", "auto"))
    parser.add_argument("--no-progress", action="store_true", help="Disable the sample progress bar")
    parser.add_argument(
        "--profile-runtime",
        action="store_true",
        help="Record per-sample stage timings and a run-level wall-clock summary",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing search_results.jsonl and skip completed sample IDs",
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    run_started = time.perf_counter()
    if args.max_new_tokens < 1 or args.max_evaluations < 0:
        raise ValueError("Generation limit must be positive and search limit cannot be negative")
    if args.max_generated_states is not None and args.max_generated_states < 1:
        raise ValueError("--max-generated-states must be positive")
    if args.beam_width < 1:
        raise ValueError("--beam-width must be positive")
    if args.audit_top_k < 0:
        raise ValueError("--audit-top-k cannot be negative")
    if args.audit_batch_size is not None and args.audit_batch_size < 1:
        raise ValueError("--audit-batch-size must be positive")
    if args.audit_top_k > 0 and not args.audit_candidate_pools:
        raise ValueError("--audit-candidate-pools is required when --audit-top-k is enabled")
    if args.audit_top_k > 0 and not args.audit_attacker_model_path:
        raise ValueError("--audit-attacker-model-path is required when --audit-top-k is enabled")
    if not 0.0 <= args.utility_threshold <= 1.0:
        raise ValueError("--utility-threshold must be in [0, 1]")
    if not 0.0 <= args.phase2_refine_min_redact_rate <= 1.0:
        raise ValueError("--phase2-refine-min-redact-rate must be in [0, 1]")
    if args.max_phase2_refiner_calls_per_item < 0:
        raise ValueError("--max-phase2-refiner-calls-per-item cannot be negative")
    if args.failure_aware_repair and not args.run_local_refine:
        raise ValueError("--failure-aware-repair requires --run-local-refine")
    if not args.embedding_model_path:
        raise ValueError("--embedding-model-path is required; set MSI_EMBEDDING_MODEL_PATH in .env or pass the argument")
    rows = (
        load_frozen_rows(args.input)
        if args.reference_response_cache
        else _read_jsonl(Path(args.input))
    )
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No search rows found")
    paired_references = ReferenceResponseStore(args.reference_response_cache) if args.reference_response_cache else None
    if paired_references is not None:
        missing = [str(row.get("sample_id")) for row in rows if paired_references.get(str(row.get("sample_id"))) is None]
        if missing:
            raise ValueError(
                "--reference-response-cache is missing frozen sample IDs: "
                + ", ".join(missing[:8])
                + (" ..." if len(missing) > 8 else "")
            )
    total_input_rows = len(rows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "search_results.jsonl"
    failure_path = output_dir / "search_failures.jsonl"
    existing_results: list[dict[str, Any]] = []
    if args.resume and output_path.exists():
        existing_results = [
            row for row in _read_jsonl(output_path)
            if row.get("status", "ok") == "ok" and row.get("sample_id") is not None
        ]
        completed_ids = {str(row["sample_id"]) for row in existing_results}
        rows = [row for row in rows if str(row.get("sample_id")) not in completed_ids]
        print(
            f"[resume] preserving {len(existing_results)} completed samples; "
            f"{len(rows)} samples remain.",
            file=sys.stderr,
            flush=True,
        )
    rows_to_process_count = len(rows)
    cache_path = Path(args.utility_cache) if args.utility_cache else output_dir / "gpt4o_utility_cache.jsonl"
    search_utility_cache_path = (
        Path(args.search_utility_cache)
        if args.search_utility_cache
        else output_dir / "search_utility_cache.jsonl"
    )
    cloud_response_cache_path = (
        Path(args.cloud_response_cache)
        if args.cloud_response_cache
        else output_dir / "cloud_response_cache.jsonl"
    )
    search_utility_cache = JSONLCache(search_utility_cache_path)

    open_judge = None
    if any(str(row.get("dataset", "")).lower() in OPEN_DATASETS for row in rows):
        api_key = os.getenv(args.api_key_env, "")
        if not api_key:
            raise ValueError(f"{args.api_key_env} is required for ShareGPT/WildChat search")
        open_judge = OperationalizeOpenUtilityJudge(
            api_key=api_key,
            model=args.open_utility_model,
            base_url=os.getenv(args.base_url_env) or None,
            cache=JSONLCache(cache_path),
        )

    config = build_runtime_fast_tie_config(
        load_fast_tie_config(),
        embedding_model_path=args.embedding_model_path,
        enable_semantic_embeddings=True,
        semantic_backend_mode=args.semantic_backend,
        semantic_device=args.semantic_device,
        semantic_local_files_only=args.semantic_local_files_only,
        strict_real_semantic_backend=args.strict_real_semantic_backend,
        recoverability_mode=args.recoverability_mode,
        recoverability_total_component=args.recoverability_total_component,
        recoverability_gbt_artifact_path=args.recoverability_gbt_artifact_path,
        recoverability_gbt_candidate_universe_path=args.recoverability_gbt_candidate_universe_path,
        recoverability_gbt_fallback=args.recoverability_gbt_fallback,
        local_exposure_mode=args.local_exposure_mode,
        exposure_aggregation_level=args.exposure_aggregation_level,
        strict_request_aware_recoverability=args.strict_request_aware_recoverability,
    )
    fast_tie = FastTIEEstimator(config)
    cloud_api_key = os.getenv(args.cloud_api_key_env, "")
    cloud_client = OpenAIChatModelClient(
        api_key=cloud_api_key,
        model=args.cloud_model,
        base_url=os.getenv(args.cloud_base_url_env) or None,
        max_tokens=args.max_new_tokens,
        cache=JSONLCache(args.cloud_response_cache) if args.cloud_response_cache else None,
        extra_body=cloud_thinking_extra_body(args.cloud_thinking_mode),
    )
    local_client = (
        HFChatModelClient(
            args.local_model_path,
            device=args.device,
            torch_dtype=args.torch_dtype,
            max_new_tokens=args.max_new_tokens,
        )
        if args.run_local_refine
        else None
    )
    dependency_enricher = RuntimeDependencyEnricher(
        checkpoint_dir=args.dependency_checkpoint_dir,
        backbone_path=args.dependency_backbone_path,
        device=args.dependency_device,
        mode=args.dependency_mode,
    )
    iu_parser = _build_parser(args) if args.iu_source == "parser_fast" else None
    search_limit = None if args.max_evaluations == 0 else args.max_evaluations
    print("[startup] loading Fast-TIE semantic backend...", file=sys.stderr, flush=True)
    fast_tie.preload()
    if local_client is not None:
        print("[startup] loading local refinement model...", file=sys.stderr, flush=True)
        local_client.preload()
    audit_reranker = _build_audit_reranker(args, output_dir, local_client)
    if audit_reranker is not None:
        print(
            f"[startup] Audit-TIE reranker ready; retaining top-{args.audit_top_k} Fast-TIE candidates.",
            file=sys.stderr,
            flush=True,
        )
    print(
        f"[startup] models ready; starting search over {len(rows)} samples.",
        file=sys.stderr,
        flush=True,
    )
    startup_seconds = time.perf_counter() - run_started
    results: list[dict[str, Any]] = list(existing_results)
    failures = 0
    evaluated_states = sum(
        int((result.get("search") or {}).get("evaluations", 0) or 0)
        for result in existing_results
    )
    try:
        output_mode = "a" if args.resume and output_path.exists() else "w"
        with output_path.open(output_mode, encoding="utf-8") as handle:
            with tqdm(
                rows,
                total=len(rows),
                desc="TE-MSI search",
                unit="sample",
                dynamic_ncols=True,
                mininterval=0.5,
                disable=args.no_progress,
            ) as progress:
                for row in progress:
                    sample_started = time.perf_counter()
                    sample_state_count = 0
                    dataset = str(row.get("dataset", "")).lower()
                    progress.set_postfix(
                        dataset=dataset,
                        states=sample_state_count,
                        ok=len(results),
                        fail=failures,
                        avg_states=f"{evaluated_states / len(results):.1f}" if results else "0.0",
                        refresh=False,
                    )
                    try:
                        parse_started = time.perf_counter()
                        if iu_parser is not None:
                            task, units = _parse_row_units(row, iu_parser)
                        else:
                            task, units = row["task"], row["information_units"]
                        parse_seconds = time.perf_counter() - parse_started
                        dependency_started = time.perf_counter()
                        units, dependency_diagnostics = dependency_enricher.enrich(
                            task,
                            str(row["prompt"]),
                            units,
                            dataset=dataset,
                        )
                        dependency_seconds = time.perf_counter() - dependency_started
                        candidate_started = time.perf_counter()
                        candidates = ActionCandidateGenerator().generate(units, task)
                        candidate_seconds = time.perf_counter() - candidate_started
                        reference_response = ""
                        reference_cloud_response = ""
                        reference_policy = None
                        reference_request = ""
                        options = list((row.get("gold") or {}).get("options") or [])
                        reference_started = time.perf_counter()
                        paired_reference = (
                            paired_references.get(str(row["sample_id"]))
                            if paired_references is not None
                            else None
                        )
                        if paired_reference is not None:
                            reference_prompt_hash = str(paired_reference.get("prompt_sha256") or "")
                            actual_prompt_hash = hashlib.sha256(str(row["prompt"]).encode("utf-8")).hexdigest()
                            if reference_prompt_hash and reference_prompt_hash != actual_prompt_hash:
                                raise ValueError(
                                    f"Reference prompt hash mismatch for sample {row['sample_id']}"
                                )
                            reference_cloud_response = str(paired_reference.get("response") or "")
                            if not reference_cloud_response.strip():
                                raise ValueError(
                                    f"Reference response is empty for sample {row['sample_id']}"
                                )
                            reference_policy, reference_observation, reference_request = build_all_retain_boundary(
                                row,
                                candidates,
                                task_override=task,
                                units_override=units,
                                dataset_override=dataset,
                                options_override=options,
                            )
                            reference_response = reference_cloud_response
                        elif dataset in OPEN_DATASETS:
                            reference_cloud_response, reference_policy, _, reference_request = build_all_retain_reference(
                                row,
                                candidates,
                                cloud_client,
                                task_override=task,
                                units_override=units,
                                dataset_override=dataset,
                                options_override=options,
                            )
                            reference_response = (
                                reference_cloud_response
                                if args.failure_aware_repair
                                else _refine_reference(
                                    local_client,
                                    row,
                                    reference_policy,
                                    reference_cloud_response,
                                    units,
                                    task,
                                    dataset,
                                    options,
                                )
                            )
                        reference_seconds = time.perf_counter() - reference_started
                        exposure_estimator = FastTIESearchExposureEstimator(
                            fast_tie,
                            task,
                            units,
                            str(row["prompt"]),
                            str(task["instruction"]),
                            dataset=dataset,
                            options=options,
                        )
                        utility_estimator = CloudSearchUtilityEstimator(
                            row,
                            cloud_client,
                            reference_response=reference_response,
                            open_judge=open_judge,
                            local_client=local_client,
                            original_prompt=str(row["prompt"]),
                            task=task,
                            information_units=units,
                            dataset=dataset,
                            options=options,
                            failure_aware_repair=args.failure_aware_repair,
                            repair_utility_threshold=args.utility_threshold,
                            phase2_refine_min_redact_rate=args.phase2_refine_min_redact_rate,
                            max_phase2_refiner_calls_per_item=args.max_phase2_refiner_calls_per_item,
                        )
                        if reference_policy is not None:
                            utility_estimator.seed_response(reference_policy, reference_cloud_response, reference_request)

                        def on_state_evaluated(details: dict[str, Any]) -> None:
                            nonlocal sample_state_count
                            sample_state_count = int(details["evaluations"])
                            progress.set_postfix(
                                dataset=dataset,
                                states=sample_state_count,
                                ok=len(results),
                                fail=failures,
                                avg_states=(
                                    f"{evaluated_states / len(results):.1f}"
                                    if results
                                    else "0.0"
                                ),
                                refresh=False,
                            )
                            progress.refresh()

                        searcher = OperationalizePriorityQueueSearcher(
                            search_limit,
                            candidate_top_k=max(1, args.audit_top_k),
                            neighbor_mode=args.neighbor_mode,
                            initial_action_strategy=args.initial_action_strategy,
                            max_generated_states=args.max_generated_states,
                            evaluate_all_retain_anchor=args.evaluate_all_retain_anchor,
                            search_strategy=args.search_strategy,
                            beam_width=args.beam_width,
                        )
                        search_started = time.perf_counter()
                        outcome = searcher.search_outcome(
                            task=task,
                            units=units,
                            candidates=candidates,
                            exposure_estimator=exposure_estimator,
                            utility_estimator=utility_estimator,
                            utility_threshold=args.utility_threshold,
                            progress_callback=on_state_evaluated,
                        )
                        search_seconds = time.perf_counter() - search_started
                        policy = outcome.selected_policy
                        selected_artifact, selected_observation = exposure_estimator.materialize_boundary(task, policy)
                        msi_representation = (
                            materialize_msi_representation(
                                outcome=outcome,
                                cloud_observation=selected_observation,
                                utility_threshold=args.utility_threshold,
                                request_artifact=selected_artifact,
                            ).to_dict()
                            if outcome.feasible else None
                        )
                        optimality = None
                        if args.optimality_check_max_units > 0 and len(units) <= args.optimality_check_max_units:
                            exhaustive = searcher.exhaustive_best(
                                task=task,
                                units=units,
                                candidates=candidates,
                                exposure_estimator=exposure_estimator,
                                utility_estimator=utility_estimator,
                                utility_threshold=args.utility_threshold,
                                max_states=args.optimality_max_states,
                            )
                            heuristic_exposure = float(policy.exposure.total_exposure)
                            optimal_exposure = exhaustive.get("optimal_exposure")
                            gap = (
                                heuristic_exposure - float(optimal_exposure)
                                if optimal_exposure is not None and exhaustive.get("complete")
                                else None
                            )
                            optimality = {
                                "checked": True,
                                "complete": bool(exhaustive.get("complete")),
                                "total_states": exhaustive.get("total_states"),
                                "evaluated_states": exhaustive.get("evaluated_states"),
                                "heuristic_exposure": heuristic_exposure,
                                "heuristic_utility": float(policy.utility.utility) if policy.utility is not None else None,
                                "heuristic_feasible": bool(
                                    policy.utility is not None
                                    and policy.utility.utility >= args.utility_threshold
                                ),
                                "optimal_feasible": bool(exhaustive.get("feasible")),
                                "optimal_exposure": optimal_exposure,
                                "optimal_utility": exhaustive.get("optimal_utility"),
                                "exposure_gap": gap,
                                "relative_exposure_gap": (
                                    gap / float(optimal_exposure)
                                    if gap is not None and optimal_exposure not in (None, 0.0)
                                    else None
                                ),
                            }
                            policy.metadata["optimality"] = optimality
                        audit_rerank = None
                        selected_snapshot = None
                        if audit_reranker is not None:
                            candidates_for_audit = list(policy.metadata.get("fast_tie_candidates") or [])
                            if candidates_for_audit:
                                audit_rerank = audit_reranker.rerank(
                                    {
                                        "sample_id": row["sample_id"],
                                        "dataset": dataset,
                                        "prompt": row["prompt"],
                                        "task": task,
                                        "gold": row.get("gold", {}),
                                        "information_units": units,
                                    },
                                    candidates_for_audit,
                                )
                                selected_snapshot = audit_rerank["selected_candidate"]
                            else:
                                audit_rerank = {
                                    "selected_candidate": None,
                                    "selected_audit_tie": None,
                                    "selected_fast_tie_rank": None,
                                    "selected_audit_rank": None,
                                    "candidate_count": 0,
                                    "finite_candidate_count": 0,
                                    "fallback": "no_fast_tie_feasible_candidate",
                                    "candidate_evaluations": [],
                                }
                            if selected_snapshot is not None:
                                selected_allocation = dict(selected_snapshot["allocation_policy"])
                                selected_metadata = dict(selected_allocation.get("metadata") or {})
                                selected_metadata["audit_rerank"] = {
                                    "selected_fast_tie_rank": audit_rerank.get("selected_fast_tie_rank"),
                                    "selected_audit_rank": audit_rerank.get("selected_audit_rank"),
                                }
                                selected_allocation["metadata"] = selected_metadata
                                policy = AllocationPolicy.from_dict(selected_allocation)
                                outcome = MSISearchOutcome(
                                    selected_policy=policy,
                                    msi_policy=policy,
                                    fallback_policy=None,
                                    status=outcome.status,
                                    utility_threshold=outcome.utility_threshold,
                                    evaluated_states=outcome.evaluated_states,
                                    evaluated_feasible_states=outcome.evaluated_feasible_states,
                                    search_complete=False,
                                    optimality_guarantee=False,
                                    optimality_scope="audit_reranked_feasible_candidates",
                                    metadata={
                                        **outcome.metadata,
                                        "selection_rule": (
                                            "minimum_audit_tie_among_fast_tie_feasible_candidates"
                                        ),
                                        "post_search_reranker": "audit_tie",
                                    },
                                )
                                reranked_artifact, reranked_observation = (
                                    exposure_estimator.materialize_boundary(task, policy)
                                )
                                msi_representation = materialize_msi_representation(
                                    outcome=outcome,
                                    cloud_observation=reranked_observation,
                                    utility_threshold=args.utility_threshold,
                                    request_artifact=reranked_artifact,
                                ).to_dict()
                                policy_dict = selected_allocation
                                observation_dict = dict(selected_snapshot["cloud_observation"])
                                cloud_response = str(selected_snapshot.get("cloud_response", ""))
                                final_response = str(selected_snapshot.get("final_response", cloud_response))
                                exposure_details = {"fast_tie": selected_snapshot.get("fast_tie")}
                                utility_details = {"evaluation": selected_snapshot.get("utility")}
                                selected_search = dict(policy.metadata)
                                selected_search["final_action_map"] = {
                                    str(unit.get("unit_id")): str(unit.get("action"))
                                    for unit in (policy_dict.get("allocated_units") or [])
                                }
                                selected_search["audit_rerank"] = {
                                    "enabled": True,
                                    "top_k_requested": args.audit_top_k,
                                    "candidate_count": audit_rerank.get("candidate_count"),
                                    "finite_candidate_count": audit_rerank.get("finite_candidate_count"),
                                    "selected_fast_tie_rank": audit_rerank.get("selected_fast_tie_rank"),
                                    "selected_audit_rank": audit_rerank.get("selected_audit_rank"),
                                    "fallback": audit_rerank.get("fallback"),
                                    "candidate_evaluations": audit_rerank.get("candidate_evaluations", []),
                                }
                                search_metadata = selected_search
                            else:
                                policy_dict = policy.to_dict()
                                _, observation = exposure_estimator.materialize_boundary(task, policy)
                                observation_dict = observation.to_dict()
                                utility_details = policy.utility.details if policy.utility is not None else {}
                                cloud_response = str(utility_details.get("cloud_response", ""))
                                final_response = str(utility_details.get("final_response", cloud_response))
                                exposure_details = policy.exposure.details if policy.exposure is not None else {}
                                search_metadata = dict(policy.metadata)
                                search_metadata["audit_rerank"] = {
                                    "enabled": True,
                                    "top_k_requested": args.audit_top_k,
                                    "candidate_count": 0,
                                    "finite_candidate_count": 0,
                                    "fallback": "no_fast_tie_feasible_candidate",
                                }
                        else:
                            policy_dict = policy.to_dict()
                            _, observation = exposure_estimator.materialize_boundary(task, policy)
                            observation_dict = observation.to_dict()
                            utility_details = policy.utility.details if policy.utility is not None else {}
                            cloud_response = str(utility_details.get("cloud_response", ""))
                            final_response = str(utility_details.get("final_response", cloud_response))
                            exposure_details = policy.exposure.details if policy.exposure is not None else {}
                            search_metadata = policy.metadata
                        result = {
                            "status": "ok",
                            "sample_id": row["sample_id"],
                            "policy_name": "te_msi_search",
                            "dataset": dataset,
                            "prompt": row["prompt"],
                            "task": task,
                            "gold": row.get("gold", {}),
                            "information_units": units,
                            "allocation_policy": policy_dict,
                            "msi_status": outcome.status.value,
                            "msi_representation": msi_representation,
                            "search_outcome": outcome.to_dict(),
                            "selected_policy_role": (
                                "msi_policy" if outcome.feasible else
                                "best_effort_fallback" if outcome.status.value == "infeasible" else
                                "unevaluated_policy"
                            ),
                            "fallback_policy": (
                                outcome.fallback_policy.to_dict() if outcome.fallback_policy else None
                            ),
                            "cloud_observation": observation_dict,
                            "minimal_cloud_request": utility_details.get("minimal_cloud_request"),
                            "cloud_response": cloud_response,
                            "final_response": final_response,
                            "fast_tie": exposure_details.get("fast_tie"),
                            "utility": utility_details.get("evaluation"),
                            "search": search_metadata,
                            "reference_response": (
                                reference_response
                                if dataset in OPEN_DATASETS or paired_references is not None
                                else None
                            ),
                            "reference_replayed": paired_reference is not None,
                            "reference_response_cache": (
                                str(args.reference_response_cache)
                                if paired_reference is not None
                                else None
                            ),
                            "diagnostics": {
                                "exposure_calls": exposure_estimator.calls,
                                "exposure": exposure_estimator.diagnostics(),
                                "utility": utility_estimator.diagnostics(),
                                "local_refine": local_client is not None,
                                "dependency_enrichment": dependency_diagnostics,
                                "audit_rerank": (
                                    {
                                        "enabled": audit_reranker is not None,
                                        "candidate_count": audit_rerank.get("candidate_count"),
                                        "selected_fast_tie_rank": audit_rerank.get("selected_fast_tie_rank"),
                                        "selected_audit_rank": audit_rerank.get("selected_audit_rank"),
                                    }
                                    if audit_rerank is not None
                                    else {"enabled": False}
                                ),
                            },
                        }
                        if args.profile_runtime:
                            result["timing"] = {
                                "parse_seconds": parse_seconds,
                                "dependency_seconds": dependency_seconds,
                                "candidate_seconds": candidate_seconds,
                                "reference_seconds": reference_seconds,
                                "search_seconds": search_seconds,
                                "sample_seconds": time.perf_counter() - sample_started,
                                "fast_tie": exposure_estimator.diagnostics(),
                                "utility": utility_estimator.diagnostics().get("timing", {}),
                            }
                        if audit_rerank is not None:
                            result["audit_tie"] = audit_rerank["selected_audit_tie"]
                            result["audit_rerank"] = audit_rerank
                        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                        handle.flush()
                        results.append(result)
                        evaluated_states += int(policy.metadata.get("evaluations", 0))
                    except Exception as exc:
                        failures += 1
                        # A Local-First state can be unmaterializable because
                        # nested/crossing IU spans leave no legal request in
                        # the configured bounded frontier. This is a
                        # per-sample search-space outcome, not a process-level
                        # failure: record it and keep the frozen run moving.
                        bounded_search_space_failure = (
                            isinstance(exc, RequestArtifactValidationError)
                            and str(exc).startswith(
                                "No materializable action state is reachable from the initial policy"
                            )
                        )
                        if args.strict and not bounded_search_space_failure:
                            raise
                        failure_record = {
                            "status": "error",
                            "sample_id": row.get("sample_id"),
                            "dataset": row.get("dataset"),
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "recoverable_search_boundary_failure": bounded_search_space_failure,
                        }
                        with failure_path.open("a", encoding="utf-8") as failure_handle:
                            failure_handle.write(
                                json.dumps(failure_record, ensure_ascii=False) + "\n"
                            )
                        tqdm.write(f"[WARN] {row.get('sample_id')}: {exc}", file=sys.stderr)
                    finally:
                        progress.set_postfix(
                            dataset=dataset,
                            ok=len(results),
                            fail=failures,
                            avg_states=f"{evaluated_states / len(results):.1f}" if results else "0.0",
                            refresh=False,
                        )
    finally:
        cloud_client.unload()
        if local_client is not None:
            local_client.unload()

    status_values = [str(result.get("msi_status") or "unevaluated") for result in results]
    msi_results = [
        result for result in results
        if result.get("msi_status") in {"exact", "approximate"}
        and isinstance(result.get("msi_representation"), dict)
    ]
    fallback_results = [
        result for result in results if isinstance(result.get("fallback_policy"), dict)
    ]
    summary = {
        "input": args.input,
        "rows_requested": total_input_rows,
        "rows_resumed": len(existing_results),
        "rows_processed_this_run": rows_to_process_count,
        "successful_samples": len(results),
        "failed_samples": failures,
        "failure_log": str(failure_path),
        "total_samples": len(results),
        "exact_msi_count": status_values.count("exact"),
        "approximate_msi_count": status_values.count("approximate"),
        "infeasible_count": status_values.count("infeasible"),
        "unevaluated_count": status_values.count("unevaluated"),
        "end_task_evaluated_count": sum(
            status in {"exact", "approximate", "infeasible"} for status in status_values
        ),
        "feasible_rate_among_end_task_evaluated": _mean([
            float(status in {"exact", "approximate"}) for status in status_values
            if status in {"exact", "approximate", "infeasible"}
        ]),
        "mean_msi_tie": _mean([
            float(result["msi_representation"]["total_exposure"]) for result in msi_results
        ]),
        "mean_msi_utility": _mean([
            float(result["msi_representation"]["utility"]) for result in msi_results
        ]),
        "mean_msi_support_size": _mean([
            float(result["msi_representation"]["support_size"]) for result in msi_results
        ]),
        "mean_fallback_tie": _mean([
            float(result["fallback_policy"]["exposure"]["total_exposure"])
            for result in fallback_results
            if (result["fallback_policy"].get("exposure") or {}).get("total_exposure") is not None
        ]),
        "mean_fallback_utility": _mean([
            float(result["fallback_policy"]["utility"]["utility"])
            for result in fallback_results
            if (result["fallback_policy"].get("utility") or {}).get("utility") is not None
        ]),
        "mean_fast_tie": _mean([
            float(result["fast_tie"]["total_exposure"])
            for result in results if isinstance(result.get("fast_tie"), dict)
        ]),
        "utility_pass_rate": _mean([
            float(bool((result.get("utility") or {}).get("passed"))) for result in results
        ]),
        "audit_rerank": {
            "enabled": audit_reranker is not None,
            "mean_audit_tie": _mean([
                float((result.get("audit_tie") or {}).get("total_exposure"))
                for result in results
                if (result.get("audit_tie") or {}).get("total_exposure") is not None
            ]),
            "audit_selection_rate": _mean([
                float(bool(result.get("audit_tie"))) for result in results
            ]) if audit_reranker is not None else None,
            "audit_rerank_change_rate": _mean([
                float((result.get("audit_rerank") or {}).get("selected_fast_tie_rank", 1) > 1)
                for result in results
                if (result.get("audit_rerank") or {}).get("selected_fast_tie_rank") is not None
            ]) if audit_reranker is not None else None,
            "mean_candidates_evaluated": _mean([
                float((result.get("audit_rerank") or {}).get("candidate_count", 0))
                for result in results
                if result.get("audit_rerank") is not None
            ]),
            "mean_selected_fast_tie_rank": _mean([
                float((result.get("audit_rerank") or {}).get("selected_fast_tie_rank"))
                for result in results
                if (result.get("audit_rerank") or {}).get("selected_fast_tie_rank") is not None
            ]),
            "attacker": _audit_attacker_diagnostics(audit_reranker),
        },
        "mean_states_evaluated": _mean([
            float((result.get("search") or {}).get("evaluations", 0)) for result in results
        ]),
        "optimality": {
            "checked_samples": sum(
                1 for result in results
                if (result.get("search") or {}).get("optimality", {}).get("checked")
            ),
            "complete_samples": sum(
                1 for result in results
                if (result.get("search") or {}).get("optimality", {}).get("complete")
            ),
            "mean_exposure_gap": _mean([
                float((result.get("search") or {}).get("optimality", {}).get("exposure_gap"))
                for result in results
                if (result.get("search") or {}).get("optimality", {}).get("exposure_gap") is not None
            ]),
            "max_exposure_gap": max([
                float((result.get("search") or {}).get("optimality", {}).get("exposure_gap"))
                for result in results
                if (result.get("search") or {}).get("optimality", {}).get("exposure_gap") is not None
            ], default=None),
            "mean_relative_exposure_gap": _mean([
                float((result.get("search") or {}).get("optimality", {}).get("relative_exposure_gap"))
                for result in results
                if (result.get("search") or {}).get("optimality", {}).get("relative_exposure_gap") is not None
            ]),
            "utility_feasible_recall": _utility_feasible_recall(results),
        },
        "cloud_model_load_count": cloud_client.model_load_count,
        "cloud_api_calls": cloud_client.api_calls,
        "cloud_backend": cloud_client.diagnostics(),
        "elapsed_seconds": elapsed_seconds,
        "mean_seconds_per_successful_sample": (
            elapsed_seconds / len(results) if results else None
        ),
        "semantic_model_load_count": int(getattr(fast_tie.semantic_backend, "model_load_count", 0)),
        "fast_tie": fast_tie.diagnostics(),
        "dependency_enrichment": {
            "mode": args.dependency_mode,
            "model_load_count": dependency_enricher.model_load_count,
            "learned_domains": sorted(dependency_enricher.learned_domains),
            "prior_domains": sorted(dependency_enricher.prior_domains),
            "fallback_reasons": dependency_enricher.fallback_reasons,
        },
        "open_utility_judge": open_judge.diagnostics() if open_judge is not None else None,
        "runtime_profile": (
            {
                "startup_seconds": startup_seconds,
                "total_wall_seconds": time.perf_counter() - run_started,
            }
            if args.profile_runtime
            else None
        ),
        "configuration": vars(args),
    }
    (output_dir / "search_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
