#!/usr/bin/env python
"""Run TE-MSI policies on normalized Operationalize-Data-Minimization data."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.versioning import fast_tie_config_from_dict, load_fast_tie_config
from te_msi.pipeline.action_comparison import ActionComparisonRunner, identity_visible_to_cloud
from te_msi.pipeline.model_client import HFChatModelClient
from te_msi.utility.reference_similarity import ReferenceSimilarityEvaluator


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


def _normalise(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def _normalise_choice_text(value: Any) -> str:
    import re

    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).split())


def _choice_score(response: str, gold: dict[str, Any]) -> float:
    choices = [str(value) for value in gold.get("options", [])]
    correct = gold.get("correct_choice")
    try:
        correct_index = int(correct)
    except (TypeError, ValueError):
        return 0.0
    if not 0 <= correct_index < len(choices):
        return 0.0
    text = str(response or "")
    letter = chr(65 + correct_index)
    explicit = None
    import re

    match = re.search(r"\b(?:answer|choice|option)\s*(?:is\s*)?[:\-]?\s*\(?([A-E])\)?\b", text, re.I)
    if match:
        explicit = match.group(1).upper()
    elif re.fullmatch(r"\s*[A-E][.)]?\s*", text, re.I):
        explicit = text.strip()[0].upper()
    if explicit is not None:
        return 1.0 if explicit == letter else 0.0
    normalized_response = _normalise_choice_text(text)
    normalized_answer = _normalise_choice_text(choices[correct_index])
    return 1.0 if normalized_answer and normalized_answer in normalized_response else 0.0


def _utility(
    row: dict[str, Any],
    policy_name: str,
    response: str,
    similarity: ReferenceSimilarityEvaluator | None,
) -> dict[str, Any]:
    dataset = str(row.get("dataset", ""))
    gold = row.get("gold") or {}
    if dataset in {"casehold", "medqa"}:
        task_score = _choice_score(response, gold)
        reference_similarity = None
        estimator = "operationalize_choice_exact_match_v1"
    else:
        reference = str(gold.get("reference_response", "") or "")
        reference_similarity = (
            similarity.similarity(response, reference)
            if similarity is not None and reference
            else None
        )
        task_score = float(reference_similarity or 0.0)
        estimator = "operationalize_reference_similarity_v1"
    return {
        "estimator": estimator,
        "task_score": float(task_score),
        "reference_semantic_similarity": reference_similarity,
        "gpt_judge_score": None,
        "local_utility_score": float(task_score),
        "formal_utility_score": None,
        "utility_field": "local_utility_score",
        "policy_name": policy_name,
        "reference_policy": "baseline_final_result" if dataset not in {"casehold", "medqa"} else "gold_choice",
        "gpt_judge_deferred": True,
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def main() -> None:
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
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")

    rows = _read_jsonl(Path(args.input))
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No benchmark rows found")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "policy_results.jsonl"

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
    similarity = ReferenceSimilarityEvaluator(
        getattr(shared_fast_tie, "semantic_backend", None) if shared_fast_tie is not None else None
    )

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
                        },
                        shared_cloud_client=shared_cloud_client,
                        shared_fast_tie_estimator=shared_fast_tie,
                    )
                    for policy_result in result["policy_results"]:
                        policy_name = str(policy_result["policy_name"])
                        utility = _utility(row, policy_name, policy_result["cloud_response"], similarity)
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
                                "gpt_judge_deferred": True,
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
        "gpt_judge_deferred": True,
        "policy_summary": [
            {
                "policy_name": policy,
                "mean_fast_tie": _mean(exposure_values[policy]),
                "mean_local_utility": _mean(utility_values[policy]),
                "rows": len(utility_values[policy]),
            }
            for policy in args.policies
        ],
        "semantic_similarity": similarity.diagnostics(),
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
