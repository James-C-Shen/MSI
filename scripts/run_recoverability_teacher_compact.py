#!/usr/bin/env python3
"""Run Audit-TIE and persist only compact, checksummed Recoverability shards."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.attacker_knowledge import get_attacker_knowledge_profile
from te_msi.audit.audit_tie import AuditTIEEstimator
from te_msi.audit.candidate_pools import CandidatePoolBuilder
from te_msi.audit.compact_teacher_store import (
    CandidateDictionary,
    RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
    compact_target_from_audit,
    scan_teacher_shards,
    stable_row_id,
    validate_done_marker,
    write_private_jsonl,
    write_teacher_shard,
)
from te_msi.audit.config import load_audit_config
from te_msi.audit.logprob_scorer import CandidateLogProbScorer
from te_msi.audit.prompt_builder import build_recovery_prompt_variant
from te_msi.audit.recoverability_gbt_split import PARTITIONS, infer_dataset, validate_primary_split
from te_msi.audit.schemas import CandidateScore
from te_msi.audit.utils import stable_hash


DATASETS = ("medqa", "casehold", "sharegpt", "wildchat")
NON_TARGET_CATEGORIES = {"task_goal", "prompt_context"}
LOCATOR_DESCRIPTOR_COLLISION_POLICY = "withhold_exact_raw_collision_v1"
PROMPT_DESCRIPTOR_COLLISION_POLICY = "withhold_exact_raw_collision_v1"
RUN_IDENTITY_IGNORED_FIELDS = {
    "run_config_hash", "run_protocol_hash", "git_commit", "initial_git_commit",
    "resume_git_commits", "resume_compatibility", "locator_descriptor_collision_policy",
    "prompt_descriptor_collision_policy",
}


class DeterministicCompactSmokeScorer:
    """Protocol/storage smoke only; never a formal Teacher."""

    model_path = "fake://compact-teacher-smoke"
    model_revision = "fake-compact-scorer-v1"
    dtype_name = "fp32"
    tokenizer = None
    temperature = 1.0

    def diagnostics(self) -> dict[str, Any]:
        return {"fake_scorer": True, "model_load_count": 0, "forward_batch_count": 0}

    def score_candidates(self, prompt: str, candidates: list[str], target: str) -> list[CandidateScore]:
        del prompt
        probability = 1.0 / len(candidates)
        return [CandidateScore(
            candidate=value, normalized_candidate=" ".join(value.lower().split()),
            total_logprob=-float(index + 1), mean_logprob=-float(index + 1), token_count=1,
            probability=probability, raw_softmax_probability=probability,
            rank=index + 1, is_target=value == target,
        ) for index, value in enumerate(candidates)]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _protocol_config(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in RUN_IDENTITY_IGNORED_FIELDS}


def resolve_run_identity(
    resolved: dict[str, Any],
    *,
    existing: dict[str, Any] | None,
    resume: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reuse completed shards only for an explicitly safe locator-hardening transition."""
    current_git = str(resolved.get("git_commit") or "unknown")
    protocol_hash = stable_hash(_protocol_config(resolved))
    identity = {
        "reused_existing_run_config_hash": False,
        "compatibility_reason": "new_run",
        "run_protocol_hash": protocol_hash,
    }
    compatible_protocol = bool(
        resume and existing
        and _protocol_config(existing) == _protocol_config(resolved)
    )
    previous_policy = (existing or {}).get("locator_descriptor_collision_policy")
    current_policy = resolved.get("locator_descriptor_collision_policy")
    compatible_locator_transition = bool(
        previous_policy in {None, LOCATOR_DESCRIPTOR_COLLISION_POLICY}
        and current_policy == LOCATOR_DESCRIPTOR_COLLISION_POLICY
    )
    previous_prompt_policy = (existing or {}).get("prompt_descriptor_collision_policy")
    current_prompt_policy = resolved.get("prompt_descriptor_collision_policy")
    compatible_prompt_transition = bool(
        previous_prompt_policy in {None, PROMPT_DESCRIPTOR_COLLISION_POLICY}
        and current_prompt_policy == PROMPT_DESCRIPTOR_COLLISION_POLICY
    )
    if compatible_protocol and compatible_locator_transition and compatible_prompt_transition:
        previous_hash = str(existing.get("run_config_hash") or "")
        if not previous_hash:
            raise ValueError("Existing compatible run config has no run_config_hash")
        resolved["initial_git_commit"] = existing.get("initial_git_commit") or existing.get("git_commit")
        prior_resumes = list(existing.get("resume_git_commits") or [])
        resolved["resume_git_commits"] = list(dict.fromkeys([*prior_resumes, current_git]))
        resolved["run_config_hash"] = previous_hash
        identity.update({
            "reused_existing_run_config_hash": True,
            "compatibility_reason": (
                "same_protocol_descriptor_collision_hardening"
                if previous_policy is None or previous_prompt_policy is None else "same_protocol"
            ),
            "previous_git_commit": existing.get("git_commit"),
            "current_git_commit": current_git,
        })
    else:
        resolved["initial_git_commit"] = current_git
        resolved["resume_git_commits"] = []
        resolved["run_config_hash"] = stable_hash(resolved)
        if resume and existing:
            identity["compatibility_reason"] = (
                "descriptor_policy_incompatible"
                if not compatible_locator_transition or not compatible_prompt_transition
                else "protocol_config_mismatch"
            )
    resolved["run_protocol_hash"] = protocol_hash
    resolved["resume_compatibility"] = identity
    return resolved, identity


def _read_selected(
    path: Path,
    *,
    allowed_samples: set[str],
    dataset: str | None,
    policy_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("sample_id")) not in allowed_samples:
                continue
            if policy_names and str(row.get("policy_name")) not in policy_names:
                continue
            resolved = infer_dataset(row)
            if dataset and resolved != dataset:
                continue
            row["dataset"] = resolved
            rows.append(row)
    return rows


def _target_count(row: dict[str, Any]) -> int:
    return sum(
        str(unit.get("semantic_category", "")).lower() not in NON_TARGET_CATEGORIES
        for unit in ((row.get("allocation_policy") or {}).get("allocated_units") or [])
    )


def _plans(rows: list[dict[str, Any]], shard_size: int, max_targets: int | None) -> list[list[dict[str, Any]]]:
    selected, consumed = [], 0
    for row in rows:
        count = _target_count(row)
        if max_targets is not None and consumed and consumed + count > max_targets:
            break
        selected.append(row); consumed += count
        if max_targets is not None and consumed >= max_targets:
            break
    plans: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_targets = 0
    for row in selected:
        count = _target_count(row)
        if current and current_targets + count > shard_size:
            plans.append(current); current, current_targets = [], 0
        current.append(row); current_targets += count
    if current:
        plans.append(current)
    return plans


def _quarantine_prefix(directory: Path, shard_id: int, reason: str) -> list[str]:
    prefix = f"shard_{shard_id:06d}."
    files = [path for path in directory.glob(prefix + "*")]
    if not files:
        return []
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = directory / "incomplete" / f"{prefix[:-1]}_{timestamp}_{reason}"
    destination.mkdir(parents=True, exist_ok=True)
    moved = []
    for path in files:
        target = destination / path.name
        os.replace(path, target)
        moved.append(str(target))
    return moved


def _debug_priority(row_id: str, channel: str) -> str:
    return stable_hash({"row_id": row_id, "channel": channel, "debug": "compact_v1"})


def _add_debug_samples(
    reservoir: dict[str, list[tuple[str, dict[str, Any]]]], *,
    source_row: dict[str, Any], audit_units: list[dict[str, Any]], profile: Any,
    per_group: int,
) -> None:
    if per_group <= 0:
        return
    allocated_units = (source_row.get("allocation_policy") or {}).get("allocated_units") or []
    allocated_by_id = {str(unit.get("unit_id") or unit.get("id")): unit for unit in allocated_units}
    for audit_unit in audit_units:
        attack = audit_unit.get("recovery_attack") or {}
        if not attack:
            continue
        unit_id = str(audit_unit.get("unit_id"))
        unit = allocated_by_id.get(unit_id, {})
        row_id = stable_row_id(str(source_row.get("sample_id")), str(source_row.get("policy_name")), unit_id)
        action = str(attack.get("action") or audit_unit.get("action") or "unknown")
        strategy = str(attack.get("strategy") or "unknown").split("_")[0]
        for channel in ("prior", "target_channel", "full_observation"):
            if channel == "full_observation" and attack.get("deterministic_observation"):
                continue
            prompt, payload = build_recovery_prompt_variant(source_row, unit, channel, profile)
            group = "|".join((str(source_row.get("dataset")), channel, action, strategy))
            sample = {
                "sensitive_data_warning": "PRIVATE: contains prompt, request, locator and candidate strings; do not commit",
                "row_id": row_id, "dataset": source_row.get("dataset"), "channel": channel,
                "action": action, "strategy_family": strategy, "prompt": prompt,
                "request": source_row.get("minimal_cloud_request"),
                "locator": payload.get("target_locator"),
                "candidates": [score.get("candidate") for score in (attack.get("candidate_scores_by_channel") or {}).get(channel, [])],
            }
            items = reservoir[group]
            items.append((_debug_priority(row_id, channel), sample))
            items.sort(key=lambda item: item[0])
            del items[per_group:]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--candidate-pools", required=True)
    parser.add_argument("--split-artifact", default="configs/recoverability_gbt_primary_split_v1.json")
    parser.add_argument("--partition", choices=PARTITIONS, required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--candidate-count", type=int, choices=(4, 8, 16, 32), default=16)
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--locator-mode", choices=("request_only", "masked_source"), default="request_only")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--attacker-batch-size", type=int)
    parser.add_argument("--output-dir", default="outputs/recoverability_teacher_c16_compact_v1")
    parser.add_argument("--cache-dir")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-targets", type=int)
    parser.add_argument("--sample-ids", nargs="*")
    parser.add_argument("--policy-names", nargs="*", help="Optional bounded policy subset for compact smoke")
    parser.add_argument("--store-total-logprob", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--store-token-level-debug", action="store_true")
    parser.add_argument("--debug-target-ids", nargs="*")
    parser.add_argument("--debug-prompt-samples-per-group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-fake-scorer", action="store_true")
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--target-leakage-policy", choices=("error", "skip"), default="error",
        help="On a guarded untransmitted-target leakage, fail or exclude that source policy row.",
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.shard_size <= 0:
        raise SystemExit("--shard-size must be positive")
    if args.store_token_level_debug:
        if not args.debug_target_ids:
            raise SystemExit("--store-token-level-debug requires bounded --debug-target-ids")
        raise SystemExit("The current CandidateLogProbScorer does not expose token-level traces; compact formal runs keep them disabled")
    split = json.loads(Path(args.split_artifact).read_text(encoding="utf-8"))
    validation = validate_primary_split(split)
    if not validation["valid"]:
        raise SystemExit(f"Invalid primary split: {validation['failures']}")
    allowed = set(split[f"{args.partition}_sample_ids"])
    if args.sample_ids:
        allowed &= set(args.sample_ids)
    rows = _read_selected(
        Path(args.input), allowed_samples=allowed, dataset=args.dataset,
        policy_names=set(args.policy_names or []) or None,
    )
    rows.sort(key=lambda row: (str(row.get("dataset")), str(row.get("sample_id")), str(row.get("policy_name"))))
    pool = CandidatePoolBuilder.load(args.candidate_pools)
    output_root = Path(args.output_dir)
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        git_commit = "unknown"
    resolved = {
        "format_version": RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
        "input": str(Path(args.input).resolve()), "candidate_pools": str(Path(args.candidate_pools).resolve()),
        "candidate_pool_hash": (pool.get("metadata") or {}).get("pool_hash"),
        "split_hash": split.get("split_hash"), "partition": args.partition, "dataset": args.dataset or "all",
        "shard_size": args.shard_size, "candidate_count": args.candidate_count,
        "attacker_profile": args.attacker_profile, "locator_mode": args.locator_mode,
        "model_path": str(Path(args.model_path).resolve()), "device": args.device, "dtype": args.dtype,
        "attacker_batch_size": args.attacker_batch_size, "max_targets": args.max_targets,
        "sample_ids_filter_hash": stable_hash(sorted(args.sample_ids or [])),
        "policy_names": sorted(args.policy_names or []),
        "store_total_logprob": args.store_total_logprob, "store_token_level_debug": False,
        "debug_prompt_samples_per_group": args.debug_prompt_samples_per_group,
        "seed": args.seed, "strict": args.strict, "fake_scorer": args.smoke_fake_scorer,
        "git_commit": git_commit,
        "locator_descriptor_collision_policy": LOCATOR_DESCRIPTOR_COLLISION_POLICY,
        "prompt_descriptor_collision_policy": PROMPT_DESCRIPTOR_COLLISION_POLICY,
    }
    run_config_path = output_root / "safe" / f"run_config_{args.partition}_{args.dataset or 'all'}.json"
    existing_run_config = None
    if args.resume and run_config_path.is_file():
        existing_run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    resolved, run_identity = resolve_run_identity(
        resolved, existing=existing_run_config, resume=args.resume,
    )
    run_config_hash = str(resolved["run_config_hash"])
    _write_json(output_root / "run_config.json", resolved)
    _write_json(run_config_path, resolved)
    environment = {
        "model_exists": Path(args.model_path).exists(), "available_disk_bytes": shutil.disk_usage(output_root).free,
        "cloud_api_called": False, "token_level_debug_stored": False,
    }
    _write_json(output_root / "environment.json", environment)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    all_plans = {dataset: _plans(values, args.shard_size, args.max_targets) for dataset, values in by_dataset.items()}
    plan_summary = {
        "partition": args.partition,
        "datasets": {
            dataset: {"samples": len({row["sample_id"] for plan in plans for row in plan}),
                      "policy_rows": sum(len(plan) for plan in plans),
                      "targets": sum(_target_count(row) for plan in plans for row in plan),
                      "shards": len(plans)}
            for dataset, plans in all_plans.items()
        },
    }
    _write_json(output_root / "safe" / f"plan_{args.partition}_{args.dataset or 'all'}.json", plan_summary)
    if args.dry_run:
        print(json.dumps(plan_summary, indent=2)); return 0
    if not args.smoke_fake_scorer and not Path(args.model_path).exists():
        raise SystemExit(f"Local Qwen model does not exist: {args.model_path}")
    profile = get_attacker_knowledge_profile(args.attacker_profile)
    profile = replace(profile, locator_mode=args.locator_mode, sees_masked_source_locator=args.locator_mode == "masked_source")
    config = load_audit_config()
    scorer = DeterministicCompactSmokeScorer() if args.smoke_fake_scorer else CandidateLogProbScorer(
        args.model_path, device=args.device, dtype=args.dtype,
        batch_size=args.attacker_batch_size or int(config["attacker"]["batch_size"]),
        max_prompt_length=int(config["attacker"]["max_prompt_length"]),
        max_candidate_tokens=int(config["attacker"]["max_candidate_tokens"]),
        scoring_mode="mean_token_logprob",
    )
    cache_path = Path(args.cache_dir or output_root / "private" / "cache") / "attack_cache.jsonl"
    estimator = AuditTIEEstimator(
        attacker_model_path=args.model_path, candidate_pool=pool, scorer=scorer,
        cache=AttackCache(cache_path), config=config, mode="strict" if args.strict else "hybrid",
        attack_types={"recovery"}, attacker_profile=profile, split=args.partition,
        max_candidates=args.candidate_count, include_candidate_scores=True,
    )
    dictionary_path = output_root / "private" / "candidate_dictionary.jsonl.gz"
    dictionary = CandidateDictionary.load_private(dictionary_path)
    debug_reservoir: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    resume_records, completed = [], 0
    skipped_target_leakage: list[dict[str, str]] = []
    for dataset, plans in all_plans.items():
        directory = output_root / args.partition / dataset
        directory.mkdir(parents=True, exist_ok=True)
        for shard_id, plan in enumerate(tqdm(plans, desc=f"Compact Teacher {args.partition}/{dataset}", disable=args.no_progress)):
            done_path = directory / f"shard_{shard_id:06d}.done.json"
            if done_path.exists():
                check = validate_done_marker(done_path, run_config_hash=run_config_hash)
                if args.resume and check["valid"]:
                    resume_records.append({"dataset": dataset, "shard_id": shard_id, "action": "skip", "reason": "compatible_done"})
                    completed += int(check["done"]["completed_target_count"]); continue
                if not args.resume:
                    raise SystemExit(f"Existing shard requires --resume or a new output directory: {done_path}")
                moved = _quarantine_prefix(directory, shard_id, "invalid")
                resume_records.append({"dataset": dataset, "shard_id": shard_id, "action": "rerun", "reason": check["failures"], "moved": moved})
            else:
                orphan = list(directory.glob(f"shard_{shard_id:06d}.*"))
                if orphan:
                    moved = _quarantine_prefix(directory, shard_id, "incomplete")
                    resume_records.append({"dataset": dataset, "shard_id": shard_id, "action": "rerun", "reason": "missing_done", "moved": moved})
            targets: list[dict[str, Any]] = []
            for source_row in plan:
                try:
                    audit = estimator.estimate(source_row).to_dict()
                except ValueError as exc:
                    message = str(exc)
                    if args.target_leakage_policy != "skip" or not message.startswith("Recovery prompt target leakage"):
                        raise
                    # Never turn an untransmitted target into an attacker prompt.  The
                    # affected policy row is excluded and only a non-reversible ID is
                    # retained for coverage accounting.
                    skipped_target_leakage.append({
                        "source_row_hash": stable_hash({
                            "sample_id": str(source_row.get("sample_id") or ""),
                            "policy_name": str(source_row.get("policy_name") or ""),
                        }),
                        "reason": "guarded_untransmitted_target_leak",
                    })
                    continue
                audit_units = audit.get("unit_exposures") or []
                for audit_unit in audit_units:
                    if audit_unit.get("recovery_attack"):
                        targets.append(compact_target_from_audit(
                            source_row, audit_unit, dataset=dataset, partition=args.partition,
                            candidate_pool_version=str(pool.get("version") or "unknown"),
                        ))
                _add_debug_samples(
                    debug_reservoir, source_row=source_row, audit_units=audit_units,
                    profile=profile, per_group=args.debug_prompt_samples_per_group,
                )
            done = write_teacher_shard(
                directory, shard_id=shard_id, partition=args.partition, dataset=dataset,
                targets=targets, candidate_dictionary=dictionary,
                candidate_dictionary_path=dictionary_path,
                run_config_hash=run_config_hash, git_commit=git_commit,
                max_candidates=args.candidate_count, store_total_logprob=args.store_total_logprob,
            )
            completed += int(done["completed_target_count"])
    debug_rows = [sample for items in debug_reservoir.values() for _, sample in items]
    if debug_rows:
        write_private_jsonl(output_root / "private" / "debug_prompt_samples.jsonl.gz", debug_rows)
    _write_json(output_root / "safe" / f"resume_{args.partition}_{args.dataset or 'all'}.json", {
        "run_config_hash": run_config_hash, "run_identity": run_identity, "records": resume_records,
    })
    _write_json(output_root / "safe" / f"skipped_target_leakage_{args.partition}_{args.dataset or 'all'}.json", {
        "count": len(skipped_target_leakage), "rows": skipped_target_leakage,
        "policy": args.target_leakage_policy,
    })
    shard_index = {
        "format_version": RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
        "run_config_hash": run_config_hash, "partition": args.partition,
        "completed_targets": completed,
        "datasets": {dataset: scan_teacher_shards(output_root / args.partition / dataset, run_config_hash=run_config_hash) for dataset in all_plans},
        "private_candidate_count": len(dictionary), "debug_prompt_sample_count": len(debug_rows),
        "skipped_target_leakage_count": len(skipped_target_leakage),
        "cloud_api_calls": 0,
    }
    _write_json(output_root / "safe" / f"shard_index_{args.partition}_{args.dataset or 'all'}.json", shard_index)
    print(json.dumps({"completed_targets": completed, "candidate_dictionary_size": len(dictionary), "debug_samples": len(debug_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
