#!/usr/bin/env python
"""Compare constrained search budgets on the same Operationalize dataset."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[1]


def _read_summary(path: Path) -> dict[str, Any]:
    summary_path = path / "search_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing search summary: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _summary_record(
    budget: int,
    output_dir: Path,
    summary: dict[str, Any],
    cache_mode: str,
    *,
    resumed: bool,
) -> dict[str, Any]:
    return {
        "budget": budget,
        "output_dir": str(output_dir),
        "successful_samples": summary.get("successful_samples"),
        "failed_samples": summary.get("failed_samples"),
        "utility_pass_rate": summary.get("utility_pass_rate"),
        "mean_fast_tie": summary.get("mean_fast_tie"),
        "mean_states_evaluated": summary.get("mean_states_evaluated"),
        "audit_rerank": summary.get("audit_rerank"),
        "cloud_api_calls": summary.get("cloud_api_calls"),
        "open_utility_api_calls": (summary.get("open_utility_judge") or {}).get("api_calls"),
        "elapsed_seconds": summary.get("elapsed_seconds"),
        "mean_seconds_per_successful_sample": summary.get("mean_seconds_per_successful_sample"),
        "cache_mode": cache_mode,
        "cloud_cache": (summary.get("cloud_backend") or {}).get("cache"),
        "utility_cache": (summary.get("open_utility_judge") or {}).get("cache"),
        "audit_cache": ((summary.get("audit_rerank") or {}).get("attacker") or {}).get("cache"),
        "dependency_enrichment": summary.get("dependency_enrichment"),
        "optimality": summary.get("optimality"),
        "resumed": resumed,
    }


def _write_sweep_summary(
    output_root: Path,
    args: argparse.Namespace,
    budgets: list[int],
    summaries: list[dict[str, Any]],
    *,
    complete: bool,
) -> dict[str, Any]:
    result = {
        "input": args.input,
        "budgets": budgets,
        "completed_budgets": [item["budget"] for item in summaries],
        "complete": complete,
        "runs": summaries,
        "configuration": vars(args),
    }
    output_path = output_root / "budget_sweep_summary.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--cloud-model", default=os.getenv("OPENAI_CLOUD_MODEL", "gpt-4.1-nano"))
    parser.add_argument("--embedding-model-path", default=os.getenv("MSI_EMBEDDING_MODEL_PATH", ""))
    parser.add_argument("--semantic-backend", choices=["auto", "sentence_transformers", "transformers"], default=os.getenv("MSI_SEMANTIC_BACKEND", "auto"))
    parser.add_argument("--semantic-device", default=os.getenv("MSI_SEMANTIC_DEVICE", "cpu"))
    parser.add_argument("--semantic-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-real-semantic-backend", action="store_true")
    parser.add_argument("--recoverability-mode", choices=["legacy_v1", "request_aware_v2", "learned_gbt_v1"], default="request_aware_v2")
    parser.add_argument("--recoverability-total-component", choices=["legacy_proxy", "observation_absolute", "residual_over_direct", "diagnostic_only"], default="residual_over_direct")
    parser.add_argument("--local-exposure-mode", choices=["legacy_indirect_only", "boundary_aware"], default="boundary_aware")
    parser.add_argument("--exposure-aggregation-level", choices=["mention", "entity"], default="entity")
    parser.add_argument("--local-model-path", default=os.getenv("MSI_LOCAL_MODEL_PATH", ""))
    parser.add_argument("--device", default=os.getenv("MSI_DEVICE", "cuda"))
    parser.add_argument("--torch-dtype", default=os.getenv("MSI_TORCH_DTYPE", "bf16"))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.getenv("MSI_MAX_NEW_TOKENS", "128")))
    parser.add_argument("--optimality-check-max-units", type=int, default=0)
    parser.add_argument("--optimality-max-states", type=int, default=256)
    parser.add_argument("--dependency-mode", default=os.getenv("MSI_DEPENDENCY_MODE", "learned_or_prior"))
    parser.add_argument("--dependency-checkpoint-dir", default=os.getenv("MSI_DEPENDENCY_CHECKPOINT_DIR", "checkpoints"))
    parser.add_argument("--dependency-backbone-path", default=os.getenv("MSI_DEPENDENCY_BACKBONE_PATH", ""))
    parser.add_argument("--dependency-device", default=os.getenv("MSI_DEPENDENCY_DEVICE", "cpu"))
    parser.add_argument("--utility-threshold", type=float, default=float(os.getenv("MSI_UTILITY_THRESHOLD", "0.8")))
    parser.add_argument("--cloud-response-cache", default=None)
    parser.add_argument("--utility-cache", default=None)
    parser.add_argument(
        "--budget-cache-mode",
        choices=["shared", "isolated"],
        default="shared",
        help="Share caches across budgets for throughput, or isolate them for fair cold/warm cost accounting.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test row limit")
    parser.add_argument("--run-local-refine", action="store_true")
    parser.add_argument("--audit-top-k", type=int, default=0)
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
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--rerun-completed-budgets",
        action="store_true",
        help="Recompute budgets that already contain search_summary.json instead of resuming them.",
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    budgets = sorted(set(args.budgets))
    if not budgets or any(budget < 1 for budget in budgets):
        raise ValueError("All budgets must be positive")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    with tqdm(budgets, desc="TE-MSI budget sweep", unit="budget", disable=args.no_progress) as progress:
        for budget in progress:
            output_dir = output_root / f"budget_{budget}"
            if (output_dir / "search_summary.json").exists() and not args.rerun_completed_budgets:
                summary = _read_summary(output_dir)
                summaries.append(_summary_record(budget, output_dir, summary, args.budget_cache_mode, resumed=True))
                _write_sweep_summary(output_root, args, budgets, summaries, complete=False)
                progress.set_postfix(budget=budget, resumed=True, refresh=False)
                continue
            if args.budget_cache_mode == "isolated":
                cloud_response_cache = str(output_dir / "cloud_response_cache.jsonl")
                utility_cache = str(output_dir / "gpt4o_utility_cache.jsonl")
                audit_cache = str(output_dir / "audit_tie_cache.jsonl") if args.audit_top_k else None
            else:
                cloud_response_cache = args.cloud_response_cache or str(output_root / "cloud_response_cache.jsonl")
                utility_cache = args.utility_cache or str(output_root / "gpt4o_utility_cache.jsonl")
                audit_cache = args.audit_cache
            command = [
                sys.executable,
                str(ROOT / "scripts" / "run_operationalize_dm_search.py"),
                "--input", args.input,
                "--output-dir", str(output_dir),
                "--cloud-model", args.cloud_model,
                "--iu-source", "parser_fast",
                "--device", args.device,
                "--torch-dtype", args.torch_dtype,
                "--max-new-tokens", str(args.max_new_tokens),
                "--optimality-check-max-units", str(args.optimality_check_max_units),
                "--optimality-max-states", str(args.optimality_max_states),
                "--max-evaluations", str(budget),
                "--utility-threshold", str(args.utility_threshold),
                "--dependency-mode", args.dependency_mode,
                "--dependency-checkpoint-dir", args.dependency_checkpoint_dir,
                "--dependency-device", args.dependency_device,
                "--cloud-response-cache", cloud_response_cache,
                "--utility-cache", utility_cache,
                "--semantic-backend", args.semantic_backend,
                "--semantic-device", args.semantic_device,
                "--semantic-local-files-only" if args.semantic_local_files_only else "--no-semantic-local-files-only",
                "--recoverability-mode", args.recoverability_mode,
                "--recoverability-total-component", args.recoverability_total_component,
                "--local-exposure-mode", args.local_exposure_mode,
                "--exposure-aggregation-level", args.exposure_aggregation_level,
            ]
            if args.strict_real_semantic_backend:
                command.append("--strict-real-semantic-backend")
            if args.audit_top_k:
                command.extend(["--audit-top-k", str(args.audit_top_k)])
            if args.audit_candidate_pools:
                command.extend(["--audit-candidate-pools", args.audit_candidate_pools])
            if args.audit_attacker_model_path:
                command.extend(["--audit-attacker-model-path", args.audit_attacker_model_path])
            command.extend([
                "--audit-attacker-device", args.audit_attacker_device,
                "--audit-attacker-dtype", args.audit_attacker_dtype,
                "--audit-mode", args.audit_mode,
                "--audit-posterior-source", args.audit_posterior_source,
            ])
            if audit_cache:
                command.extend(["--audit-cache", audit_cache])
            if args.audit_minimum_attack_coverage is not None:
                command.extend(["--audit-minimum-attack-coverage", str(args.audit_minimum_attack_coverage)])
            if args.audit_include_candidate_scores:
                command.append("--audit-include-candidate-scores")
            if args.embedding_model_path:
                command.extend(["--embedding-model-path", args.embedding_model_path])
            if args.local_model_path:
                command.extend(["--local-model-path", args.local_model_path])
            if args.dependency_backbone_path:
                command.extend(["--dependency-backbone-path", args.dependency_backbone_path])
            if args.limit is not None:
                command.extend(["--limit", str(args.limit)])
            if args.run_local_refine:
                command.append("--run-local-refine")
            if args.strict:
                command.append("--strict")
            subprocess.run(command, cwd=ROOT, check=True)
            summary = _read_summary(output_dir)
            summaries.append(_summary_record(budget, output_dir, summary, args.budget_cache_mode, resumed=False))
            _write_sweep_summary(output_root, args, budgets, summaries, complete=False)
            progress.set_postfix(
                budget=budget,
                pass_rate=summary.get("utility_pass_rate"),
                states=summary.get("mean_states_evaluated"),
                refresh=False,
            )

    result = _write_sweep_summary(output_root, args, budgets, summaries, complete=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
