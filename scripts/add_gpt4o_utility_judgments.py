#!/usr/bin/env python
"""Add optional GPT-4o Utility-v1 judgments without rerunning local models."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.utility.cache import JSONLCache
from te_msi.utility.aggregation import compute_formal_utility
from te_msi.utility.gpt4o_judge import (
    GPT4OUtilityJudge,
    build_judge_payload,
    compute_judge_cache_key,
)
from te_msi.utility.schemas import GPTUtilityJudgment
from te_msi.config.env import load_project_env


DIMENSIONS = ("correctness", "relevance", "completeness", "uncertainty_calibration", "confidence")


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean_judgment(values: list[GPTUtilityJudgment]) -> tuple[GPTUtilityJudgment, dict[str, float]]:
    means = {name: statistics.fmean(getattr(item, name) for item in values) for name in DIMENSIONS}
    std = {name: statistics.pstdev(getattr(item, name) for item in values) if len(values) > 1 else 0.0 for name in DIMENSIONS}
    return GPTUtilityJudgment(
        predicted_diagnosis=values[0].predicted_diagnosis,
        diagnosis_correct=statistics.fmean(float(item.diagnosis_correct) for item in values) >= 0.5,
        correctness=means["correctness"], relevance=means["relevance"], completeness=means["completeness"],
        uncertainty_calibration=means["uncertainty_calibration"],
        overall_judge_score=statistics.fmean(item.overall_judge_score for item in values),
        confidence=means["confidence"], rationale=values[0].rationale,
    ), std


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description="Post-process policy results with GPT-4o Utility Judge")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=os.getenv("OPENAI_UTILITY_JUDGE_MODEL", "gpt-4o"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--cache", default="gpt4o_utility_cache.jsonl")
    parser.add_argument("--judge-input-mode", choices=["safe", "raw"], default="safe")
    parser.add_argument("--judge-repeats", type=int, default=1)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.max_concurrency != 1:
        print("[WARN] Current implementation processes sequentially to preserve deterministic output order.", file=sys.stderr)
    key = os.getenv(args.api_key_env, "")
    if not key:
        raise SystemExit(f"Environment variable {args.api_key_env} is required")
    output = Path(args.output)
    if not args.resume:
        output.unlink(missing_ok=True)
    completed = set()
    existing_rows: dict[tuple[str, str], dict[str, Any]] = {}
    if output.exists():
        existing_rows = {
            (str(row.get("sample_id")), str(row.get("policy_name"))): row
            for row in _read(output)
        }
        completed = set(existing_rows)
    rows = _read(Path(args.input))
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("sample_id"))].append(row)
    cache = JSONLCache(args.cache)
    judge = GPT4OUtilityJudge(
        key, args.model, os.getenv(args.base_url_env) or None,
        cache=None, max_retries=args.max_retries,
    )
    from te_msi.utility.versioning import load_utility_config
    utility_config = load_utility_config()
    processed = 0
    with output.open("a", encoding="utf-8") as handle:
        for sample_id, sample_rows in groups.items():
            if args.limit is not None and processed >= args.limit:
                break
            pending = [row for row in sample_rows if (sample_id, row.get("policy_name")) not in completed]
            if not pending:
                continue
            reference = next((row.get("cloud_response", "") for row in sample_rows if row.get("policy_name") == "all_retain"), "")
            sample = {
                "clinical_prompt": sample_rows[0].get("clinical_prompt", ""),
                "prompt": sample_rows[0].get("prompt", ""),
                "gold": sample_rows[0].get("gold", {}),
            }
            judgments: dict[str, GPTUtilityJudgment] = {}
            for source_row in sample_rows:
                source_policy = str(source_row.get("policy_name"))
                existing = existing_rows.get((sample_id, source_policy), {})
                saved = (existing.get("utility") or {}).get("gpt_judgment")
                if isinstance(saved, dict):
                    judgments[source_policy] = GPTUtilityJudgment(**saved)
            diagnostics: dict[str, Any] = {}
            for row in pending:
                policy = str(row.get("policy_name"))
                try:
                    payload = build_judge_payload(
                        sample, policy, str(row.get("cloud_response", "")), reference, args.judge_input_mode
                    )
                    cache_key = compute_judge_cache_key(args.model, payload)
                    cached = cache.get(cache_key)
                    saved_repeats = cached.get("judgment_repeats", []) if cached else []
                    if not isinstance(saved_repeats, list):
                        saved_repeats = []
                    if len(saved_repeats) >= max(1, args.judge_repeats):
                        repeats = [GPTUtilityJudgment(**value) for value in saved_repeats[: args.judge_repeats]]
                    else:
                        repeats = [
                            judge.judge(sample, policy, str(row.get("cloud_response", "")), reference, args.judge_input_mode)
                            for _ in range(max(1, args.judge_repeats))
                        ]
                        cache.put(cache_key, {
                            "model": args.model,
                            "judge_input_mode": args.judge_input_mode,
                            "judgment": repeats[0].to_dict(),
                            "judgment_repeats": [value.to_dict() for value in repeats],
                        })
                    judgment, std = _mean_judgment(repeats)
                    judgments[policy] = judgment
                    diagnostics[policy] = {"repeats": [value.to_dict() for value in repeats], "dimension_std": std}
                except Exception as exc:
                    diagnostics[policy] = {"error_type": type(exc).__name__, "error": str(exc)}
                    if args.strict:
                        raise
            formal_scores: dict[str, float | None] = {}
            for source_row in sample_rows:
                source_policy = str(source_row.get("policy_name"))
                prior = source_row.get("utility") or {}
                judgment = judgments.get(source_policy)
                formal_scores[source_policy] = compute_formal_utility(
                    float(prior.get("task_score", 0.0)),
                    float(prior.get("reference_semantic_similarity") or 0.0),
                    judgment.overall_judge_score if judgment is not None else None,
                    utility_config,
                )
            reference_formal = formal_scores.get("all_retain")
            for row in pending:
                policy = str(row.get("policy_name"))
                enriched = dict(row)
                if policy in judgments:
                    utility = dict(row.get("utility") or {})
                    utility["gpt_judge_score"] = judgments[policy].overall_judge_score
                    utility["formal_utility_score"] = formal_scores[policy]
                    utility["utility_delta_vs_all_retain"] = (
                        formal_scores[policy] - reference_formal
                        if formal_scores[policy] is not None and reference_formal is not None else None
                    )
                    utility["utility_retention_vs_all_retain"] = (
                        formal_scores[policy] / reference_formal
                        if formal_scores[policy] is not None and reference_formal is not None and reference_formal > 1e-8 else None
                    )
                    utility["gpt_judgment"] = judgments[policy].to_dict()
                    utility["gpt_judge_diagnostics"] = diagnostics[policy]
                    utility.setdefault("metadata", {})["judge_input_mode"] = args.judge_input_mode
                    utility["metadata"]["judge_model"] = args.model
                    enriched["utility"] = utility
                else:
                    enriched.setdefault("warnings", []).append("gpt_judge_failed")
                    enriched["gpt_judge_diagnostics"] = diagnostics.get(policy)
                handle.write(json.dumps(enriched, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
            processed += 1
    final_diagnostics = {
        "output": str(output), "samples_processed": processed, "judge": judge.diagnostics(),
        "cache": cache.diagnostics(), "judge_input_mode": args.judge_input_mode,
        "judge_repeats": args.judge_repeats,
    }
    diagnostics_path = output.parent / "gpt4o_utility_diagnostics.json"
    diagnostics_path.write_text(json.dumps(final_diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(final_diagnostics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
