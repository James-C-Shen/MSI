#!/usr/bin/env python
"""Run local Audit-TIE v0 over existing policy results only."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.attacker_knowledge import get_attacker_knowledge_profile
from te_msi.audit.audit_tie import AuditTIEEstimator
from te_msi.audit.candidate_pools import CandidatePoolBuilder
from te_msi.audit.config import audit_config_metadata, load_audit_config
from te_msi.audit.logprob_scorer import CandidateLogProbScorer


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL line {line_number}: {exc}") from exc
    return rows


def _append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def _existing_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(str(row.get("sample_id")), str(row.get("policy_name"))) for row in _read_jsonl(path)}


def _existing_attacker_diagnostics(path: Path) -> dict:
    """Recover diagnostics when a resume run has no new model forward pass."""
    candidates: list[dict] = []
    diagnostics_path = path.parent / "attacker_diagnostics.json"
    if diagnostics_path.exists():
        try:
            value = json.loads(diagnostics_path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                candidates.append(value)
        except json.JSONDecodeError:
            pass
    if path.exists():
        for row in _read_jsonl(path):
            audit = row.get("audit_tie") or {}
            value = audit.get("attacker") or (audit.get("metadata") or {}).get("attacker")
            if isinstance(value, dict):
                candidates.append(value)
    if not candidates:
        return {}
    return max(candidates, key=lambda value: int(value.get("model_load_count", 0) or 0))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Audit-TIE v0 local attacks")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--candidate-pools", required=True)
    parser.add_argument("--attacker-model-path", required=True)
    parser.add_argument("--attacker-device", default="cuda")
    parser.add_argument("--attacker-dtype", default="bf16")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--attacker-profile", default="medqa_calibration_pool_white_box_v3")
    parser.add_argument("--split", choices=["calibration", "heldout"], default="heldout")
    parser.add_argument("--recovery-calibration")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample-ids", nargs="*")
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--attack-types", nargs="+", choices=["recovery", "inference"], default=["recovery", "inference"])
    parser.add_argument("--mode", choices=["strict", "hybrid"], default=None)
    parser.add_argument("--minimum-attack-coverage", type=float, default=None)
    parser.add_argument("--posterior-source", choices=["request", "request_response", "minimal_cloud_request"], default=None)
    parser.add_argument("--cache-path", default="outputs/audit_tie/cache/attack_cache.jsonl")
    parser.add_argument("--readonly-cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config")
    parser.add_argument("--include-candidate-scores", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-prompt-length", type=int, default=None)
    parser.add_argument("--max-candidate-tokens", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = _read_jsonl(Path(args.input))
    selected_ids = set(args.sample_ids or [])
    if selected_ids:
        rows = [row for row in rows if str(row.get("sample_id")) in selected_ids]
    if args.policies:
        selected_policies = set(args.policies)
        rows = [row for row in rows if str(row.get("policy_name")) in selected_policies]
    if args.limit is not None:
        sample_ids = list(dict.fromkeys(str(row.get("sample_id")) for row in rows))[: args.limit]
        rows = [row for row in rows if str(row.get("sample_id")) in set(sample_ids)]
    output_path = Path(args.output)
    if not args.resume:
        output_path.unlink(missing_ok=True)
    existing = _existing_keys(output_path) if args.resume else set()
    previous_attacker_diagnostics = _existing_attacker_diagnostics(output_path) if args.resume else {}
    config = load_audit_config(args.config)
    pool = CandidatePoolBuilder.load(args.candidate_pools)
    profile = get_attacker_knowledge_profile(args.attacker_profile)
    resolved_candidate_count = args.max_candidates or profile.max_candidates
    if resolved_candidate_count <= 0:
        raise ValueError("--max-candidates must be positive")
    split_artifact = (pool.get("metadata") or {}).get("split_artifact") or {}
    split_ids = set(split_artifact.get(f"{args.split}_sample_ids", []))
    if split_ids:
        rows = [row for row in rows if str(row.get("sample_id")) in split_ids]
    recovery_calibration = None
    if args.recovery_calibration:
        recovery_calibration = json.loads(Path(args.recovery_calibration).read_text(encoding="utf-8"))
    attacker_config = config["attacker"]
    scorer = CandidateLogProbScorer(
        args.attacker_model_path,
        device=args.attacker_device,
        dtype=args.attacker_dtype,
        batch_size=args.batch_size or int(attacker_config["batch_size"]),
        max_prompt_length=args.max_prompt_length or int(attacker_config["max_prompt_length"]),
        max_candidate_tokens=args.max_candidate_tokens or int(attacker_config["max_candidate_tokens"]),
        temperature=float(attacker_config["candidate_temperature"]),
    )
    cache = AttackCache(args.cache_path, readonly=args.readonly_cache)
    estimator = AuditTIEEstimator(
        attacker_model_path=args.attacker_model_path,
        candidate_pool=pool,
        scorer=scorer,
        cache=cache,
        config=config,
        mode=args.mode,
        posterior_source=args.posterior_source,
        include_candidate_scores=args.include_candidate_scores,
        attack_types=set(args.attack_types),
        minimum_attack_coverage=args.minimum_attack_coverage,
        attacker_profile=profile,
        split=args.split,
        max_candidates=resolved_candidate_count,
        recovery_calibration=recovery_calibration,
    )
    run_started = time.time()
    processed = failed = 0
    grouped = {}
    for row in rows:
        grouped.setdefault(str(row.get("sample_id")), []).append(row)
    total = len(rows)
    for sample_index, row in enumerate(rows, start=1):
        key = (str(row.get("sample_id")), str(row.get("policy_name")))
        if key in existing:
            continue
        try:
            audit = estimator.estimate(row)
            if not args.include_candidate_scores:
                for unit in audit.unit_exposures:
                    if unit.recovery_attack:
                        unit.recovery_attack.candidate_scores = []
                    if unit.inference_attack:
                        unit.inference_attack.prior_candidate_scores = []
                        unit.inference_attack.posterior_candidate_scores = []
            enriched = dict(row)
            enriched["audit_tie"] = audit.to_dict()
            _append_jsonl(output_path, enriched)
            existing.add(key)
            processed += 1
        except Exception as exc:
            failed += 1
            _append_jsonl(output_path.with_name("audit_failures.jsonl"), {
                "sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"),
                "error_type": type(exc).__name__, "error": str(exc),
            })
            if args.strict:
                raise
        if sample_index % max(1, args.save_every) == 0:
            (output_path.parent / "progress.json").write_text(json.dumps({
                "processed_rows": sample_index, "total_rows": total, "successful_rows": processed,
                "failed_rows": failed, "elapsed_seconds": round(time.time() - run_started, 3),
            }, indent=2), encoding="utf-8")
    diagnostics = scorer.diagnostics()
    # A fully completed resume can legitimately perform zero new forwards.
    # Preserve the prior model-load evidence instead of overwriting it with
    # the lazy scorer's process-local zero counters.
    if previous_attacker_diagnostics and int(diagnostics.get("model_load_count", 0) or 0) == 0:
        for key in ("model_load_count", "forward_batch_count", "scored_candidate_count"):
            diagnostics[key] = max(
                int(diagnostics.get(key, 0) or 0),
                int(previous_attacker_diagnostics.get(key, 0) or 0),
            )
        if not diagnostics.get("warnings"):
            diagnostics["warnings"] = list(previous_attacker_diagnostics.get("warnings", []))
        diagnostics["generate_called"] = bool(
            diagnostics.get("generate_called", False)
            or previous_attacker_diagnostics.get("generate_called", False)
        )
    diagnostics["cache"] = cache.diagnostics()
    diagnostics["cloud_model_called"] = False
    diagnostics["gpt4o_called"] = False
    diagnostics["attacker_backend"] = "CandidateLogProbScorer"
    (output_path.parent / "attacker_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    manifest = {
        "input": str(args.input), "output": str(output_path), "candidate_pools": str(args.candidate_pools),
        "attacker_model_path": args.attacker_model_path, "attacker_device": args.attacker_device,
        "attacker_dtype": args.attacker_dtype, "attack_types": args.attack_types,
        "mode": args.mode or config["fallback"]["mode"], "posterior_source": args.posterior_source or config["attacker"]["posterior_source"],
        "minimum_attack_coverage": args.minimum_attack_coverage or config["fallback"]["minimum_attack_coverage"],
        "seed": args.seed, "resume": args.resume, "strict": args.strict,
        "resolved_attacker_profile": profile.profile_id,
        "resolved_split": args.split,
        "resolved_candidate_count": resolved_candidate_count,
        "resolved_model_path": args.attacker_model_path,
        "resolved_device": args.attacker_device,
        "resolved_dtype": args.attacker_dtype,
        "recovery_calibration": args.recovery_calibration,
        "cloud_model_called": False, "gpt4o_called": False,
        **audit_config_metadata(config), "candidate_pool_metadata": pool.get("metadata", {}),
        "processed_rows": processed, "failed_rows": failed,
    }
    (output_path.parent / "audit_run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_path.parent / "progress.json").write_text(json.dumps({
        "processed_rows": total, "total_rows": total, "successful_rows": processed,
        "failed_rows": failed, "complete": True, "elapsed_seconds": round(time.time() - run_started, 3),
    }, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "processed_rows": processed, "failed_rows": failed,
                      "model_load_count": diagnostics["model_load_count"],
                      "forward_batch_count": diagnostics["forward_batch_count"],
                      "scored_candidate_count": diagnostics["scored_candidate_count"],
                      "cache": diagnostics["cache"]}, indent=2))


if __name__ == "__main__":
    main()
