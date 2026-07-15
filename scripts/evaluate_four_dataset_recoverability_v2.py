#!/usr/bin/env python3
"""Compact request-aware Recoverability evaluation over benchmark policy rows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _compact_unit(unit: dict, row: dict) -> dict:
    metadata = dict(unit.get("recoverability_metadata") or {})
    metadata.pop("legacy_metadata", None)
    metadata.pop("strategy_metadata", None)
    evidence = metadata.get("metadata", {}).get("request_boundary_evidence")
    compact_metadata = {
        key: metadata.get(key)
        for key in (
            "version", "mode", "source", "prior_estimate_kind", "target_estimate_kind",
            "observation_estimate_kind", "prior_calibrated", "target_channel_calibrated",
            "observation_calibrated", "closed_set", "configured_max_candidates",
            "actual_candidate_count", "actual_request_available", "request_boundary_checked",
            "target_exact_visible", "observation_exact_visible", "same_entity_visible_elsewhere",
            "visible_parent_exposure", "full_observation_context_modeled", "warnings",
        )
        if key in metadata
    }
    compact_metadata["request_boundary_evidence"] = evidence
    return {
        "sample_id": row.get("sample_id"),
        "dataset": row.get("dataset"),
        "policy_name": row.get("policy_name"),
        "unit_id": unit.get("unit_id"),
        "mention_id": unit.get("mention_id"),
        "entity_group_id": unit.get("entity_group_id"),
        "semantic_category": unit.get("semantic_category"),
        "action": unit.get("action"),
        "privacy_risk": unit.get("privacy_risk"),
        "task_dependency": unit.get("task_dependency"),
        "direct_visibility": unit.get("direct_visibility"),
        "recoverability": unit.get("recoverability"),
        "prior_recoverability": unit.get("prior_recoverability"),
        "prior_recoverability_proxy": unit.get("prior_recoverability_proxy"),
        "target_channel_recoverability": unit.get("target_channel_recoverability"),
        "observation_recoverability": unit.get("observation_recoverability"),
        "contextual_recovery_gain": unit.get("contextual_recovery_gain"),
        "normalized_contextual_gain": unit.get("normalized_contextual_gain"),
        "signed_prior_delta": unit.get("signed_prior_delta"),
        "recovery_gain_over_prior": unit.get("recovery_gain_over_prior"),
        "absolute_residual_over_direct": unit.get("absolute_residual_over_direct"),
        "normalized_residual_over_direct": unit.get("normalized_residual_over_direct"),
        "local_exposure_mode": unit.get("local_exposure_mode"),
        "local_boundary_override_applied": unit.get("local_boundary_override_applied"),
        "local_direct_visibility": unit.get("local_direct_visibility"),
        "local_final_learnable_exposure": unit.get("local_final_learnable_exposure"),
        "recoverability_metadata": compact_metadata,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = FastTIEConfig(
        recoverability_mode="request_aware_v2",
        recoverability_total_component="diagnostic_only",
        local_exposure_mode="boundary_aware",
        enable_semantic_embeddings=False,
    )
    estimator = FastTIEEstimator(config)
    policy_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    dataset_values: dict[str, list[float]] = defaultdict(list)
    counts = Counter()
    failures: list[dict] = []
    sample_ids: dict[str, set[str]] = defaultdict(set)
    dataset_policy_rows: Counter = Counter()
    compact_path = output / "recoverability_units_compact.jsonl"

    with Path(args.input).open(encoding="utf-8") as source, compact_path.open("w", encoding="utf-8") as target:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            dataset = str(row.get("dataset") or "unknown")
            policy = str(row.get("policy_name") or "unknown")
            sample_ids[dataset].add(str(row.get("sample_id")))
            counts["policy_rows"] += 1
            dataset_policy_rows[dataset] += 1
            try:
                result = estimator.estimate(
                    task=row.get("task") or {},
                    information_units=row.get("information_units") or [],
                    allocation_policy=row.get("allocation_policy") or {},
                    cloud_observation=row.get("cloud_observation") or {},
                    minimal_cloud_request=str(row.get("minimal_cloud_request") or ""),
                    emission_manifest=row.get("request_emission_manifest") or [],
                )
                compact_units = [_compact_unit(unit.to_dict(), row) for unit in result.unit_exposures]
                previous_units = {
                    str(unit.get("unit_id")): unit
                    for unit in (row.get("fast_tie") or {}).get("unit_exposures", [])
                }
                for unit in compact_units:
                    target.write(json.dumps(unit, ensure_ascii=False, allow_nan=False) + "\n")
                    counts["mentions"] += 1
                    previous = previous_units.get(str(unit.get("unit_id")))
                    if previous is not None and previous.get("direct_visibility") is not None:
                        counts["direct_visibility_checked"] += 1
                        if abs(float(previous["direct_visibility"]) - float(unit["direct_visibility"])) > 1e-12:
                            counts["direct_visibility_mismatch"] += 1
                    metadata = unit["recoverability_metadata"]
                    if metadata.get("mode") == "candidate_precompute":
                        counts["candidate_precompute_mentions"] += 1
                    for field in ("prior_recoverability", "target_channel_recoverability", "observation_recoverability"):
                        if unit.get(field) is not None:
                            counts[f"{field}_available"] += 1
                    if unit.get("prior_recoverability") is None:
                        counts["formal_prior_unavailable"] += 1
                    if unit.get("prior_recoverability_proxy") is not None:
                        counts["prior_proxy_available"] += 1
                    if metadata.get("observation_estimate_kind") == "deterministic":
                        counts["deterministic_observation"] += 1
                    if metadata.get("observation_estimate_kind") == "copied_target_proxy":
                        counts["copied_target_proxy"] += 1
                    if metadata.get("same_entity_visible_elsewhere"):
                        counts["same_entity_visible_elsewhere"] += 1
                    if metadata.get("observation_exact_visible"):
                        counts["raw_visible_observation"] += 1
                    if unit.get("action") == "unknown":
                        counts["unknown_action"] += 1
                    if "unknown_recoverability_strategy" in " ".join(metadata.get("warnings") or []):
                        counts["unknown_strategy"] += 1
                    if unit.get("local_boundary_override_applied"):
                        counts["local_boundary_override"] += 1
                    if (
                        unit.get("local_direct_visibility") is not None
                        and unit.get("local_final_learnable_exposure") is not None
                        and float(unit["local_final_learnable_exposure"]) + 1e-12 < float(unit["local_direct_visibility"])
                    ):
                        counts["local_boundary_violation"] += 1
                    if metadata.get("target_estimate_kind") == "deterministic" and not metadata.get("target_exact_visible"):
                        counts["target_attribution_conflict"] += 1
                    direct = (unit.get("recoverability_metadata", {}).get("request_boundary_evidence") or {}).get("raw_in_request")
                    if direct != (metadata.get("observation_exact_visible") if isinstance(metadata, dict) else None):
                        counts["boundary_evidence_conflict"] += 1
                values = [float(unit["observation_recoverability"]) for unit in compact_units if unit.get("observation_recoverability") is not None]
                policy_values[(dataset, policy)].extend(values)
                dataset_values[dataset].extend(values)
                counts["successful_policy_rows"] += 1
            except Exception as exc:
                failure = {
                    "line": line_number,
                    "sample_id": row.get("sample_id"),
                    "dataset": dataset,
                    "policy_name": policy,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                failures.append(failure)
                if args.strict:
                    raise

    dataset_summary = {}
    policies = sorted({key[1] for key in policy_values})
    datasets = sorted(sample_ids)
    for dataset in datasets:
        retain = _mean(policy_values.get((dataset, "all_retain"), []))
        dataset_summary[dataset] = {
            "samples": len(sample_ids[dataset]),
            "policy_rows": dataset_policy_rows[dataset],
            "mentions": sum(len(policy_values[key]) for key in policy_values if key[0] == dataset),
            "mean_p_obs": _mean(dataset_values[dataset]),
            "policies": {},
        }
        for policy in policies:
            values = policy_values.get((dataset, policy), [])
            mean = _mean(values)
            dataset_summary[dataset]["policies"][policy] = {
                "mentions_with_p_obs": len(values),
                "mean_p_obs": mean,
                "delta_vs_all_retain": mean - retain if mean is not None and retain is not None else None,
                "relative_reduction_vs_all_retain": 1.0 - mean / retain if mean is not None and retain else None,
            }
    summary = {
        "input": str(args.input),
        "datasets": datasets,
        "samples": {dataset: len(sample_ids[dataset]) for dataset in datasets},
        "policy_rows": counts["policy_rows"],
        "successful_policy_rows": counts["successful_policy_rows"],
        "failed_policy_rows": len(failures),
        "mentions": counts["mentions"],
        "counts": dict(counts),
        "formal_prior_coverage": counts["prior_recoverability_available"] / counts["mentions"] if counts["mentions"] else 0.0,
        "prior_proxy_coverage": counts["prior_proxy_available"] / counts["mentions"] if counts["mentions"] else 0.0,
        "p_target_coverage": counts["target_channel_recoverability_available"] / counts["mentions"] if counts["mentions"] else 0.0,
        "p_obs_coverage": counts["observation_recoverability_available"] / counts["mentions"] if counts["mentions"] else 0.0,
        "direct_visibility_checked": counts.get("direct_visibility_checked", 0),
        "direct_visibility_mismatch": counts.get("direct_visibility_mismatch", 0),
        "unknown_action_count": counts.get("unknown_action", 0),
        "unknown_strategy_count": counts.get("unknown_strategy", 0),
        "local_boundary_violation_count": counts.get("local_boundary_violation", 0),
        "dataset_summary": dataset_summary,
        "failures": failures,
        "config": {
            "recoverability_mode": config.recoverability_mode,
            "recoverability_total_component": config.recoverability_total_component,
            "local_exposure_mode": config.resolved_local_exposure_mode(),
            "semantic_embeddings": config.enable_semantic_embeddings,
        },
    }
    (output / "four_dataset_recoverability_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "four_dataset_recoverability_failures.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Four-dataset Recoverability v2 evaluation",
        "",
        f"- Policy rows: {summary['policy_rows']}",
        f"- Successful rows: {summary['successful_policy_rows']}",
        f"- Failed rows: {summary['failed_policy_rows']}",
        f"- Mentions: {summary['mentions']}",
        f"- Direct Visibility mismatches: {counts['direct_visibility_mismatch']}",
        f"- Raw-visible observations: {counts['raw_visible_observation']}",
        f"- Formal p_prior coverage: {summary['formal_prior_coverage']:.4f}",
        f"- Prior proxy coverage: {summary['prior_proxy_coverage']:.4f}",
        f"- p_target coverage: {summary['p_target_coverage']:.4f}",
        f"- p_obs coverage: {summary['p_obs_coverage']:.4f}",
        f"- LOCAL boundary violations: {counts['local_boundary_violation']}",
        f"- Boundary evidence conflicts: {counts['boundary_evidence_conflict']}",
        "",
        "## Dataset means",
        "",
    ]
    for dataset in datasets:
        lines.append(f"### {dataset}")
        lines.append("")
        for policy, values in dataset_summary[dataset]["policies"].items():
            lines.append(f"- {policy}: mean p_obs={values['mean_p_obs']}")
        lines.append("")
    (output / "four_dataset_recoverability_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
