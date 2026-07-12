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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.versioning import fast_tie_config_from_dict, load_fast_tie_config
from te_msi.baseline.operationalize_utility import OperationalizeOpenUtilityJudge, evaluate_dataset_utility
from te_msi.pipeline.action_comparison import ActionComparisonRunner, identity_visible_to_cloud
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.utility.cache import JSONLCache
from te_msi.config.env import load_project_env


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


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--backbone-path", default="")
    parser.add_argument("--cloud-model-path", required=True)
    parser.add_argument("--embedding-model-path", default=None)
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
    parser.add_argument("--run-cloud", action="store_true", help="Run the real cloud model; default is dry-run")
    parser.add_argument("--disable-semantic-embeddings", action="store_true")
    parser.add_argument("--open-utility-model", default=os.getenv("OPENAI_UTILITY_JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--utility-cache", default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")

    rows = _read_jsonl(Path(args.input))
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No benchmark rows found")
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
    )
    shared_cloud_client = (
        HFChatModelClient(
            args.cloud_model_path,
            device=args.device,
            torch_dtype=args.torch_dtype,
            max_new_tokens=args.max_new_tokens,
        )
        if args.run_cloud
        else None
    )
    shared_fast_tie = None
    if not args.disable_semantic_embeddings or args.embedding_model_path:
        config_data = load_fast_tie_config()
        config = fast_tie_config_from_dict(
            config_data,
            embedding_model_path=args.embedding_model_path,
            enable_semantic_embeddings=not args.disable_semantic_embeddings,
        )
        shared_fast_tie = FastTIEEstimator(config)
    counts = defaultdict(int)
    utility_values: dict[str, list[float]] = defaultdict(list)
    exposure_values: dict[str, list[float]] = defaultdict(list)
    written = 0
    failures = 0
    try:
        with output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                try:
                    result = runner.run(
                        prompt=str(row["prompt"]),
                        task_type=str(row["task"]["task_type"]),
                        instruction=str(row["instruction"]),
                        domain=str(row["task"].get("domain") or "auto"),
                        policy_names=list(args.policies),
                        parsed_input={
                            "task": row["task"],
                            "prompt": row["prompt"],
                            "information_units": row["information_units"],
                            "dataset": row["dataset"],
                            "gold": row["gold"],
                        },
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
                            "policy_name": policy_name,
                            "allocation_policy": policy_result["allocation_policy"],
                            "cloud_observation": policy_result["cloud_observation"],
                            "minimal_cloud_request": policy_result["minimal_cloud_request"],
                            "cloud_response": policy_result["cloud_response"],
                            "final_response": policy_result["final_response"],
                            "fast_tie": exposure,
                            "utility": utility,
                            "identity_visible_to_cloud": identity_visible_to_cloud(policy_result),
                            "metadata": {
                                "dry_run": not args.run_cloud,
                                "gpt_judge_deferred": not args.run_cloud,
                                "baseline": "Operationalize-Data-Minimization",
                            },
                        }
                        handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                        counts[(row["dataset"], policy_name)] += 1
                        if isinstance(utility.get("local_utility_score"), (int, float)):
                            utility_values[policy_name].append(float(utility["local_utility_score"]))
                        if isinstance(exposure.get("total_exposure"), (int, float)):
                            exposure_values[policy_name].append(float(exposure["total_exposure"]))
                        written += 1
                except Exception as exc:
                    failures += 1
                    if args.strict:
                        raise
                    print(f"[WARN] {row.get('sample_id')}: {exc}", file=sys.stderr)
    finally:
        if shared_cloud_client is not None:
            shared_cloud_client.unload()

    summary = {
        "input": str(args.input),
        "rows": len(rows),
        "policy_rows": written,
        "failed_samples": failures,
        "policies": list(args.policies),
        "datasets": sorted({str(row.get("dataset")) for row in rows}),
        "dry_run": not args.run_cloud,
        "gpt_judge_deferred": not args.run_cloud,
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
