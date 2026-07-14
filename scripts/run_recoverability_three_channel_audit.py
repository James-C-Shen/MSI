#!/usr/bin/env python3
"""Run a bounded local three-channel Recoverability audit.

This entry point deliberately reuses the existing Audit-TIE execution path so
the three channels, candidate scorer, cache, and boundary checks cannot drift
into a parallel implementation.  It writes raw attack results locally; raw
values and model outputs must not be committed.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from dataclasses import replace

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.attacker_knowledge import get_attacker_knowledge_profile
from te_msi.audit.audit_tie import AuditTIEEstimator
from te_msi.audit.candidate_pools import CandidatePoolBuilder, write_candidate_pool
from te_msi.audit.config import load_audit_config
from te_msi.audit.logprob_scorer import CandidateLogProbScorer
from te_msi.audit.recovery_split import validate_sample_entity_split
from te_msi.audit.recoverability_gbt_split import PARTITIONS, validate_primary_split
from te_msi.audit.schemas import CandidateScore
from te_msi.audit.utils import stable_hash


def _read_jsonl(path: Path, *, sample_ids: set[str] | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL line {line_number}: {exc}") from exc
            if sample_ids is not None and str(row.get("sample_id")) not in sample_ids:
                continue
            rows.append(row)
    return rows


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _append(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a bounded local Recoverability three-channel audit")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--candidate-pools")
    parser.add_argument("--split-artifact")
    parser.add_argument("--split-output", default="configs/recoverability_three_channel_split_v1.json")
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--locator-mode", choices=["request_only", "masked_source"], default=None)
    parser.add_argument("--split", choices=["calibration", "heldout", *PARTITIONS], default="heldout")
    parser.add_argument("--candidate-count", type=int, choices=[4, 8, 16, 32], default=16)
    parser.add_argument("--sample-ids", nargs="*")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-targets", type=int)
    parser.add_argument("--policy-names", nargs="*")
    parser.add_argument("--categories", nargs="*")
    parser.add_argument("--strategies", nargs="*")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--attacker-batch-size", type=int)
    parser.add_argument("--scoring-mode", choices=["mean_token_logprob", "total_logprob"], default="mean_token_logprob")
    parser.add_argument("--recovery-calibration")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--estimate-only", action="store_true", help="write target/runtime/disk estimates without loading the model")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--allow-unavailable", action="store_true", help="write an environment/blocker report without running the model")
    parser.add_argument("--smoke-fake-scorer", action="store_true", help="use a deterministic fake scorer for plumbing smoke only")
    parser.add_argument("--include-candidate-scores", action=argparse.BooleanOptionalAction, default=True)
    return parser


def _environment(model_path: str, device: str, dtype: str, fake_scorer: bool = False) -> dict:
    value: dict = {
        "model_path": model_path,
        "model_exists": Path(model_path).exists(),
        "resolved_device": device,
        "resolved_dtype": dtype,
        "cloud_api_called": False,
        "fake_scorer": fake_scorer,
    }
    try:
        import torch
        value.update({
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()),
        })
    except Exception as exc:
        value["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import shutil
        value["disk_free_bytes"] = int(shutil.disk_usage(ROOT).free)
    except Exception as exc:
        value["disk_error"] = f"{type(exc).__name__}: {exc}"
    if fake_scorer:
        value["attacker_backend"] = "DeterministicFakeScorer (plumbing smoke only)"
    elif device.startswith("cuda") and not value.get("cuda_available", False):
        value["blocker"] = "CUDA unavailable; real local attacker scoring was not run"
    elif not value["model_exists"]:
        value["blocker"] = "local attacker model path does not exist"
    return value


class _DeterministicFakeScorer:
    """A scorer for protocol smoke tests, never a privacy/model result."""

    model_path = "fake://recoverability-three-channel-smoke"
    model_revision = "fake-scorer-v1"
    dtype_name = "fp32"
    tokenizer = None
    temperature = 1.0

    def diagnostics(self) -> dict:
        return {"model_load_count": 0, "forward_batch_count": 0, "scored_candidate_count": 0, "fake_scorer": True}

    def score_candidates(self, prompt: str, candidates: list[str], target: str) -> list[CandidateScore]:
        del prompt
        probability = 1.0 / len(candidates)
        return [
            CandidateScore(
                candidate=value, normalized_candidate=value.lower(), total_logprob=-1.0,
                mean_logprob=-1.0, token_count=1, probability=probability,
                rank=index + 1, is_target=value == target,
                raw_softmax_probability=probability,
            )
            for index, value in enumerate(candidates)
        ]


def _filter_targets(rows: list[dict], args: argparse.Namespace, split_artifact: dict) -> list[dict]:
    selected_ids = set(args.sample_ids or [])
    if selected_ids:
        rows = [row for row in rows if str(row.get("sample_id")) in selected_ids]
    split_ids = set(split_artifact.get(f"{args.split}_sample_ids", []))
    if split_ids:
        rows = [row for row in rows if str(row.get("sample_id")) in split_ids]
    if args.policy_names:
        wanted = set(args.policy_names)
        rows = [row for row in rows if str(row.get("policy_name")) in wanted]
    if args.categories or args.strategies:
        wanted_categories = {str(value).strip().lower() for value in (args.categories or [])}
        wanted_strategies = {str(value).strip().lower() for value in (args.strategies or [])}
        filtered = []
        for row in rows:
            units = ((row.get("allocation_policy") or {}).get("allocated_units") or [])
            matched = False
            for unit in units:
                category = str(unit.get("semantic_category", unit.get("category", "unknown"))).strip().lower()
                metadata = unit.get("metadata") if isinstance(unit.get("metadata"), dict) else {}
                transform = metadata.get("transform") if isinstance(metadata.get("transform"), dict) else metadata
                strategy = str(transform.get("strategy", "unknown")).strip().lower() if isinstance(transform, dict) else "unknown"
                category_ok = not wanted_categories or category in wanted_categories
                strategy_ok = not wanted_strategies or strategy in wanted_strategies
                matched = matched or (category_ok and strategy_ok)
            if matched:
                filtered.append(row)
        rows = filtered
    if args.limit is not None:
        sample_ids = list(dict.fromkeys(str(row.get("sample_id")) for row in rows))[: args.limit]
        rows = [row for row in rows if str(row.get("sample_id")) in set(sample_ids)]
    if args.max_targets is not None and args.max_targets >= 0:
        if args.max_targets == 0:
            return []
        selected = []
        count = 0
        for row in rows:
            units = ((row.get("allocation_policy") or {}).get("allocated_units") or [])
            attackable = [unit for unit in units if str(unit.get("semantic_category", "")).lower() not in {"task_goal", "prompt_context"}]
            if selected and count + len(attackable) > args.max_targets:
                break
            selected.append(row)
            count += len(attackable)
            if count >= args.max_targets:
                break
        rows = selected
    return rows


def _summary(results: list[dict]) -> dict:
    channels = ("raw_prior_closed_set_probability", "raw_target_closed_set_probability", "raw_observation_closed_set_probability")
    calibrated = ("calibrated_prior_closed_set_probability", "calibrated_target_closed_set_probability", "calibrated_observation_closed_set_probability")
    values = {key: [] for key in channels + calibrated}
    actions = Counter()
    prompt_guards = Counter()
    targets = 0
    deterministic = 0
    for row in results:
        for unit in ((row.get("audit_tie") or {}).get("unit_exposures") or []):
            attack = unit.get("recovery_attack") or {}
            if not attack:
                continue
            targets += 1
            actions[str(unit.get("action"))] += 1
            deterministic += int(bool(attack.get("deterministic_observation")))
            for key in values:
                if attack.get(key) is not None:
                    values[key].append(float(attack[key]))
            for guard in ((attack.get("metadata") or {}).get("prompt_guards") or {}).values():
                prompt_guards["passed" if guard.get("passed") else "failed"] += 1
    return {
        "policy_rows": len(results),
        "targets": targets,
        "deterministic_observation": deterministic,
        "actions": dict(actions),
        "prompt_guards": dict(prompt_guards),
        "means": {key: sum(items) / len(items) if items else None for key, items in values.items()},
        "coverage": {key: len(items) / targets if targets else 0.0 for key, items in values.items()},
    }


def main() -> int:
    args = build_parser().parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    environment = _environment(args.model_path, args.device, args.dtype, args.smoke_fake_scorer)
    _write(output / "environment.json", environment)

    if args.candidate_pools:
        pool = CandidatePoolBuilder.load(args.candidate_pools)
        split_artifact = (
            json.loads(Path(args.split_artifact).read_text(encoding="utf-8"))
            if args.split_artifact
            else (pool.get("metadata") or {}).get("split_artifact") or {}
        )
        partition_ids = set(split_artifact.get(f"{args.split}_sample_ids", []))
        if args.sample_ids:
            requested_ids = set(args.sample_ids)
            partition_ids = partition_ids & requested_ids if partition_ids else requested_ids
        rows = _read_jsonl(Path(args.input), sample_ids=partition_ids or None)
    else:
        if args.split in PARTITIONS:
            raise SystemExit("Primary GBT partitions require --candidate-pools and --split-artifact")
        rows = _read_jsonl(Path(args.input))
        builder = CandidatePoolBuilder(seed=args.seed)
        split_result = builder.build_split(rows, source_file=args.input)
        pool = split_result["calibration_pool"]
        split_artifact = split_result["split_artifact"]
        write_candidate_pool(output / "candidate_pool.json", pool)
        _write(Path(args.split_output), split_artifact)
    split_validation = (
        validate_primary_split(split_artifact)
        if split_artifact.get("version") == "recoverability_gbt_primary_split_v1"
        else validate_sample_entity_split(split_artifact)
    ) if split_artifact else {
        "valid": False, "failures": ["split_artifact_missing"]
    }
    _write(output / "split_validation.json", split_validation)
    _write(output / "candidate_pool_summary.json", {
        "version": pool.get("version"),
        "pool_hash": (pool.get("metadata") or {}).get("pool_hash"),
        "pool_id": (pool.get("metadata") or {}).get("pool_id"),
        "source_split": (pool.get("metadata") or {}).get("source_split"),
        "category_sizes": {key: len(value) for key, value in (pool.get("categories") or {}).items()},
        "candidate_pool_metadata": pool.get("metadata", {}),
    })

    profile = get_attacker_knowledge_profile(args.attacker_profile)
    if args.locator_mode:
        profile = replace(profile, locator_mode=args.locator_mode, sees_masked_source_locator=args.locator_mode == "masked_source")
    selected_rows = _filter_targets(rows, args, split_artifact)
    config = load_audit_config()
    resolved = {
        "input": str(Path(args.input)),
        "output_dir": str(output),
        "resolved_model_path": args.model_path,
        "resolved_attacker_profile": profile.profile_id,
        "resolved_locator_mode": profile.locator_mode,
        "resolved_split": args.split,
        "resolved_candidate_count": args.candidate_count,
        "resolved_sample_ids": sorted({str(row.get("sample_id")) for row in selected_rows}),
        "resolved_policy_names": sorted({str(row.get("policy_name")) for row in selected_rows}),
        "resolved_device": args.device,
        "resolved_dtype": args.dtype,
        "resolved_attacker_batch_size": args.attacker_batch_size or int(config["attacker"]["batch_size"]),
        "resolved_seed": args.seed,
        "candidate_set_protocol": "same_candidate_set_all_channels_v1",
        "attacker_backend": "DeterministicFakeScorer" if args.smoke_fake_scorer else "CandidateLogProbScorer",
        "recovery_calibration": args.recovery_calibration,
        "dataset_hash": stable_hash(rows),
        "split_hash": split_artifact.get("split_hash"),
        "cloud_api_called": False,
    }
    _write(output / "run_config.json", resolved)

    if args.estimate_only:
        target_count = sum(
            str(unit.get("semantic_category", "")).lower() not in {"task_goal", "prompt_context"}
            for row in selected_rows
            for unit in ((row.get("allocation_policy") or {}).get("allocated_units") or [])
        )
        # Conservative scaling from the latest local c4 run (195 s / 987 targets,
        # 106 MB / 987 targets). Score vectors and JSON overhead are deliberately
        # overestimated for c16 so an execution is not started into a full disk.
        candidate_scale = args.candidate_count / 4.0
        plan = {
            "status": "estimate_only",
            "partition": args.split,
            "samples": len({str(row.get("sample_id")) for row in selected_rows}),
            "policy_rows": len(selected_rows),
            "targets": target_count,
            "maximum_channel_attacks": target_count * 3,
            "configured_candidate_count": args.candidate_count,
            "estimated_seconds_from_c4_reference": round(target_count * (195.0 / 987.0) * candidate_scale, 1),
            "estimated_output_bytes_conservative": int(target_count * (106_324_084 / 987.0) * max(1.0, candidate_scale * 1.5)),
            "disk_free_bytes": environment.get("disk_free_bytes"),
            "assumptions": [
                "runtime scales linearly with candidate count",
                "deterministic observation skips are not subtracted",
                "output estimate includes a 1.5x c16 score-vector safety factor",
            ],
        }
        _write(output / "execution_plan.json", plan)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    blocker = environment.get("blocker")
    if blocker and not args.allow_unavailable:
        raise SystemExit(f"Environment blocked local attack: {blocker}. Re-run with --allow-unavailable for a report.")
    if blocker:
        _write(output / "failures.json", [{"type": "environment_blocked", "reason": blocker}])
        _write(output / "attack_summary_raw.json", {"status": "blocked", "reason": blocker, **resolved})
        _write(output / "prompt_validation.json", {"status": "not_run"})
        _write(output / "cache_summary.json", {"status": "not_run"})
        return 0

    recovery_calibration = None
    if args.recovery_calibration:
        recovery_calibration = json.loads(Path(args.recovery_calibration).read_text(encoding="utf-8"))
    scorer = _DeterministicFakeScorer() if args.smoke_fake_scorer else CandidateLogProbScorer(
        args.model_path, device=args.device, dtype=args.dtype,
        batch_size=args.attacker_batch_size or int(config["attacker"]["batch_size"]),
        max_prompt_length=int(config["attacker"]["max_prompt_length"]),
        max_candidate_tokens=int(config["attacker"]["max_candidate_tokens"]),
        scoring_mode=args.scoring_mode,
    )
    cache_path = Path(args.cache_dir or (output / "cache")) / "attack_cache.jsonl"
    cache = AttackCache(cache_path)
    estimator = AuditTIEEstimator(
        attacker_model_path=args.model_path, candidate_pool=pool, scorer=scorer, cache=cache,
        config=config, mode="strict" if args.strict else "hybrid", attack_types={"recovery"},
        attacker_profile=profile, split=args.split, max_candidates=args.candidate_count,
        recovery_calibration=recovery_calibration,
    )
    result_path = output / "three_channel_results_raw.jsonl"
    if not args.resume:
        result_path.unlink(missing_ok=True)
    failures: list[dict] = []
    results: list[dict] = _read_jsonl(result_path) if args.resume and result_path.exists() else []
    existing_keys = {(str(row.get("sample_id")), str(row.get("policy_name"))) for row in results}
    started = time.time()
    completed_rows = 0
    failed_rows = 0
    target_count = 0
    with tqdm(
        selected_rows,
        desc=f"Recoverability ({args.split})",
        unit="policy",
        disable=args.no_progress,
    ) as progress:
        for row in progress:
            key = (str(row.get("sample_id")), str(row.get("policy_name")))
            if key in existing_keys:
                progress.set_postfix(ok=completed_rows, failed=failed_rows, targets=target_count, status="cached")
                continue
            try:
                audit = estimator.estimate(row)
                if not args.include_candidate_scores:
                    for unit in audit.unit_exposures:
                        if unit.recovery_attack:
                            unit.recovery_attack.candidate_scores = []
                            unit.recovery_attack.candidate_scores_by_channel = {}
                            metadata = unit.recovery_attack.metadata
                            if isinstance(metadata, dict):
                                metadata["variant_candidate_scores"] = {}
                enriched = {"sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"), "audit_tie": audit.to_dict()}
                _append(result_path, enriched)
                results.append(enriched)
                existing_keys.add(key)
                completed_rows += 1
                target_count += sum(1 for unit in audit.unit_exposures if unit.recovery_attack)
                progress.set_postfix(ok=completed_rows, failed=failed_rows, targets=target_count, status="ok")
            except Exception as exc:
                failure = {"sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"), "error_type": type(exc).__name__, "error": str(exc)}
                failures.append(failure)
                failed_rows += 1
                _append(output / "failures.jsonl", failure)
                tqdm.write(
                    f"[WARN] {row.get('sample_id')}:{row.get('policy_name')}: "
                    f"{type(exc).__name__}: {exc}"
                )
                progress.set_postfix(ok=completed_rows, failed=failed_rows, targets=target_count, status="failed")
                if args.strict:
                    raise
    summary = _summary(results)
    summary.update({"status": "complete", "elapsed_seconds": round(time.time() - started, 3), **resolved})
    _write(output / "attack_summary_raw.json", summary)
    prompt_counts = Counter()
    for row in results:
        for unit in ((row.get("audit_tie") or {}).get("unit_exposures") or []):
            for guard in ((unit.get("recovery_attack") or {}).get("metadata") or {}).get("prompt_guards", {}).values():
                prompt_counts["passed" if guard.get("passed") else "failed"] += 1
    _write(output / "prompt_validation.json", {"counts": dict(prompt_counts), "passed": not prompt_counts.get("failed")})
    _write(output / "cache_summary.json", cache.diagnostics())
    _write(output / "failures.json", failures)
    if recovery_calibration:
        calibrated_path = output / "three_channel_results_calibrated.jsonl"
        calibrated_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in results),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
