#!/usr/bin/env python
"""Run real Fast-TIE-prioritized action search on Operationalize datasets."""

from __future__ import annotations

import argparse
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
from te_msi.allocation.cloud_observation import CloudObservationBuilder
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
    build_all_retain_reference,
)
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.versioning import fast_tie_config_from_dict, load_fast_tie_config
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.pipeline.model_client import OpenAIChatModelClient
from te_msi.pipeline.result_fusion import fuse_with_local_model
from te_msi.parser.ner_llm_parser import NERLLMInformationParser
from te_msi.schemas import Task
from te_msi.utility.cache import JSONLCache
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
    )
    parser.preload()
    return parser


def _parse_row_units(row: dict[str, Any], iu_parser: NERLLMInformationParser) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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
    return parsed_task.to_dict(), [unit.to_dict() for unit in parsed_units]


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
        batch_size=int(attacker["batch_size"]),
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
    parser.add_argument("--embedding-model-path", default=os.getenv("MSI_EMBEDDING_MODEL_PATH", ""))
    parser.add_argument("--local-model-path", default=os.getenv("MSI_LOCAL_MODEL_PATH", "/home/shenchenxi/models/Qwen2.5-7B-Instruct"))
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
        "--search-strategy",
        choices=["beam", "priority_queue"],
        default=os.getenv("MSI_SEARCH_STRATEGY", "beam"),
        help="Use Beam Search first and fall back to Priority Queue when no feasible state is found",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=4,
        help="Number of states retained per Beam layer",
    )
    parser.add_argument(
        "--max-generated-states",
        type=int,
        default=None,
        help="Optional hard limit on unique states prepared by the search",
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
    parser.add_argument("--run-local-refine", action="store_true")
    parser.add_argument(
        "--failure-aware-repair",
        action="store_true",
        help=(
            "Call the local refiner only after a cloud answer fails the utility "
            "threshold; repaired states remain eligible for normal search expansion"
        ),
    )
    parser.add_argument(
        "--phase2-refine-min-redact-rate",
        type=float,
        default=0.0,
        help="Minimum REDACT-equivalent (local or obfuscate) rate required to invoke repair",
    )
    parser.add_argument(
        "--max-phase2-refiner-calls-per-item",
        type=int,
        default=0,
        help="Maximum failure-aware local-refiner calls per item; 0 means unlimited",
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
    parser.add_argument("--gliner-model-path", default=os.getenv("MSI_GLINER_MODEL_PATH", "urchade/gliner_multi-v2.1"))
    parser.add_argument("--gliner-threshold", type=float, default=env_float("MSI_GLINER_THRESHOLD", 0.45))
    parser.add_argument("--gliner-device", default=os.getenv("MSI_GLINER_DEVICE", "auto"))
    parser.add_argument("--no-progress", action="store_true", help="Disable the sample progress bar")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.max_evaluations < 0:
        raise ValueError("Generation limit must be positive and search limit cannot be negative")
    if args.max_generated_states is not None and args.max_generated_states < 1:
        raise ValueError("--max-generated-states must be positive")
    if args.beam_width < 1:
        raise ValueError("--beam-width must be positive")
    if args.audit_top_k < 0:
        raise ValueError("--audit-top-k cannot be negative")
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
    if not args.dependency_backbone_path:
        args.dependency_backbone_path = args.embedding_model_path

    rows = _read_jsonl(Path(args.input))
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No search rows found")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "search_results.jsonl"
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

    config = fast_tie_config_from_dict(
        load_fast_tie_config(),
        embedding_model_path=args.embedding_model_path,
        enable_semantic_embeddings=True,
    )
    fast_tie = FastTIEEstimator(config)
    cloud_api_key = os.getenv(args.cloud_api_key_env, "")
    cloud_client = OpenAIChatModelClient(
        api_key=cloud_api_key,
        model=args.cloud_model,
        base_url=os.getenv(args.cloud_base_url_env) or None,
        max_tokens=args.max_new_tokens,
        cache=JSONLCache(cloud_response_cache_path),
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
    results: list[dict[str, Any]] = []
    failures = 0
    evaluated_states = 0
    try:
        with output_path.open("w", encoding="utf-8") as handle:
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
                        if iu_parser is not None:
                            task, units = _parse_row_units(row, iu_parser)
                        else:
                            task, units = row["task"], row["information_units"]
                        units, dependency_diagnostics = dependency_enricher.enrich(
                            task,
                            str(row["prompt"]),
                            units,
                            dataset=dataset,
                        )
                        candidates = ActionCandidateGenerator().generate(units, task)
                        reference_response = ""
                        reference_cloud_response = ""
                        reference_policy = None
                        reference_request = ""
                        options = list((row.get("gold") or {}).get("options") or [])
                        if dataset in OPEN_DATASETS:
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
                            persistent_utility_cache=search_utility_cache,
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
                            max_generated_states=args.max_generated_states,
                            evaluate_all_retain_anchor=args.evaluate_all_retain_anchor,
                            search_strategy=args.search_strategy,
                            beam_width=args.beam_width,
                        )
                        policy = searcher.search(
                            task=task,
                            units=units,
                            candidates=candidates,
                            exposure_estimator=exposure_estimator,
                            utility_estimator=utility_estimator,
                            utility_threshold=args.utility_threshold,
                            progress_callback=on_state_evaluated,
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
                                observation = CloudObservationBuilder().build(task, policy.allocated_units)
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
                            observation = CloudObservationBuilder().build(task, policy.allocated_units)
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
                            "cloud_observation": observation_dict,
                            "minimal_cloud_request": utility_details.get("minimal_cloud_request"),
                            "cloud_response": cloud_response,
                            "final_response": final_response,
                            "fast_tie": exposure_details.get("fast_tie"),
                            "utility": utility_details.get("evaluation"),
                            "search": search_metadata,
                            "reference_response": reference_response if dataset in OPEN_DATASETS else None,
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
                        if audit_rerank is not None:
                            result["audit_tie"] = audit_rerank["selected_audit_tie"]
                            result["audit_rerank"] = audit_rerank
                        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                        handle.flush()
                        results.append(result)
                        evaluated_states += int(policy.metadata.get("evaluations", 0))
                    except Exception as exc:
                        failures += 1
                        if args.strict:
                            raise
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

    elapsed_seconds = time.perf_counter() - run_started
    summary = {
        "input": args.input,
        "rows_requested": len(rows),
        "successful_samples": len(results),
        "failed_samples": failures,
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
        "configuration": vars(args),
    }
    (output_dir / "search_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
