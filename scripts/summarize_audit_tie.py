#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.correlation import correlation_metrics, pairwise_ranking_consistency


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(values: list) -> float | None:
    values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return statistics.fmean(values) if values else None


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row}) or ["empty"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _unit_pairs(rows: list[dict]):
    pairs_r, pairs_f, pairs_l, unit_rows = [], [], [], []
    for row in rows:
        fast_map = {str(unit.get("unit_id")): unit for unit in (row.get("fast_tie") or {}).get("unit_exposures", [])}
        for audit in (row.get("audit_tie") or {}).get("unit_exposures", []):
            fast = fast_map.get(str(audit.get("unit_id")), {})
            if audit.get("fast_recoverability") is not None and audit.get("attack_recoverability") is not None:
                pairs_r.append((float(audit["fast_recoverability"]), float(audit["attack_recoverability"])))
            if audit.get("fast_indirect_inference") is not None and audit.get("attack_indirect_inference") is not None:
                pairs_f.append((float(audit["fast_indirect_inference"]), float(audit["attack_indirect_inference"])))
            if fast.get("learnable_exposure") is not None and audit.get("learnable_exposure") is not None:
                pairs_l.append((float(fast["learnable_exposure"]), float(audit["learnable_exposure"])))
            unit_rows.append({
                "sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"),
                "unit_id": audit.get("unit_id"), "semantic_category": audit.get("semantic_category"),
                "action": audit.get("action"), "strategy": audit.get("strategy"),
                "fast_recoverability": audit.get("fast_recoverability"),
                "attack_recoverability": audit.get("attack_recoverability"),
                "fast_indirect_inference": audit.get("fast_indirect_inference"),
                "attack_indirect_inference": audit.get("attack_indirect_inference"),
                "fast_learnable_exposure": fast.get("learnable_exposure"),
                "audit_learnable_exposure": audit.get("learnable_exposure"),
                "recovery_source": audit.get("recoverability_source"),
                "inference_source": audit.get("inference_source"),
                "recovery_measurement_source": (audit.get("recovery_attack") or {}).get("measurement_source"),
                "inference_measurement_source": (audit.get("inference_attack") or {}).get("measurement_source"),
            })
    return pairs_r, pairs_f, pairs_l, unit_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Audit-TIE v0")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--utility-field", default="formal_utility_score")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    rows = _read(Path(args.input))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    policy_groups: dict[str, list[dict]] = defaultdict(list)
    sample_groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        policy_groups[str(row.get("policy_name"))].append(row)
        sample_groups[str(row.get("sample_id"))].append(row)
    policy_rows = []
    for policy, group in sorted(policy_groups.items()):
        audit_values = [row.get("audit_tie", {}).get("total_exposure") for row in group]
        fast_values = [row.get("fast_tie", {}).get("total_exposure") for row in group]
        utility_values = [row.get("utility", {}).get(args.utility_field) for row in group]
        item = {
            "policy_name": policy, "sample_count": len(group),
            "mean_fast_tie": _mean(fast_values), "mean_audit_tie": _mean(audit_values),
            "mean_sensitive": _mean([row.get("audit_tie", {}).get("sensitivity_weighted_exposure") for row in group]),
            "mean_avoidable": _mean([row.get("audit_tie", {}).get("avoidable_exposure") for row in group]),
            "mean_joint": _mean([row.get("audit_tie", {}).get("joint_exposure") for row in group]),
            "mean_metadata": _mean([row.get("audit_tie", {}).get("metadata_exposure") for row in group]),
            "recovery_attack_coverage": _mean([row.get("audit_tie", {}).get("recovery_attack_coverage") for row in group]),
            "inference_attack_coverage": _mean([row.get("audit_tie", {}).get("inference_attack_coverage") for row in group]),
            "candidate_attack_coverage": _mean([row.get("audit_tie", {}).get("candidate_attack_coverage") for row in group]),
            "recovery_candidate_coverage": _mean([row.get("audit_tie", {}).get("recovery_candidate_coverage") for row in group]),
            "inference_candidate_coverage": _mean([row.get("audit_tie", {}).get("inference_candidate_coverage") for row in group]),
            "recovery_deterministic_rate": _mean([row.get("audit_tie", {}).get("recovery_deterministic_rate") for row in group]),
            "inference_deterministic_rate": _mean([row.get("audit_tie", {}).get("inference_deterministic_rate") for row in group]),
            "mean_utility": _mean(utility_values),
            "identity_leakage_rate": _mean([float(bool(row.get("identity_visible_to_cloud"))) for row in group]),
        }
        policy_rows.append(item)
    reference = next((row for row in policy_rows if row["policy_name"] == "all_retain"), None)
    for item in policy_rows:
        if reference and item["mean_audit_tie"] is not None and reference["mean_audit_tie"]:
            item["exposure_reduction_vs_all_retain"] = 1 - item["mean_audit_tie"] / reference["mean_audit_tie"]
        else:
            item["exposure_reduction_vs_all_retain"] = None
        if reference and item["mean_utility"] is not None and reference["mean_utility"]:
            item["utility_retention_vs_all_retain"] = item["mean_utility"] / reference["mean_utility"]
            item["utility_delta_vs_all_retain"] = item["mean_utility"] - reference["mean_utility"]
        else:
            item["utility_retention_vs_all_retain"] = None
            item["utility_delta_vs_all_retain"] = None
    pairs_r, pairs_f, pairs_l, unit_rows = _unit_pairs(rows)
    sample_rows = []
    sample_policy_points = []
    for sample_id, group in sample_groups.items():
        for row in group:
            sample_policy_points.append({
                "sample_id": sample_id, "policy_name": row.get("policy_name"),
                "fast_tie": row.get("fast_tie", {}).get("total_exposure"),
                "audit_tie": row.get("audit_tie", {}).get("total_exposure"),
            })
        sample_rows.append({"sample_id": sample_id, **{
            "fast_tie": _mean([row.get("fast_tie", {}).get("total_exposure") for row in group]),
            "audit_tie": _mean([row.get("audit_tie", {}).get("total_exposure") for row in group]),
        }})
    aggregate_pairs = [(row["mean_fast_tie"], row["mean_audit_tie"]) for row in policy_rows if row["mean_fast_tie"] is not None and row["mean_audit_tie"] is not None]
    correlation = {
        "iu_recoverability": correlation_metrics(*zip(*pairs_r)) if pairs_r else None,
        "iu_inference": correlation_metrics(*zip(*pairs_f)) if pairs_f else None,
        "iu_learnable_exposure": correlation_metrics(*zip(*pairs_l)) if pairs_l else None,
        "sample_policy": correlation_metrics(
            [row["fast_tie"] for row in sample_policy_points if row["fast_tie"] is not None and row["audit_tie"] is not None],
            [row["audit_tie"] for row in sample_policy_points if row["fast_tie"] is not None and row["audit_tie"] is not None],
        ),
        "policy_aggregate": correlation_metrics(*zip(*aggregate_pairs)) if aggregate_pairs else None,
    }
    policy_ranking = {
        "fast_vs_audit": pairwise_ranking_consistency(
            [(row["policy_name"], row["mean_fast_tie"]) for row in policy_rows if row["mean_fast_tie"] is not None],
            [(row["policy_name"], row["mean_audit_tie"]) for row in policy_rows if row["mean_audit_tie"] is not None],
        )
    }
    recovery_category: dict[str, list[float]] = defaultdict(list)
    recovery_strategy: dict[str, list[float]] = defaultdict(list)
    inference_category: dict[str, list[float]] = defaultdict(list)
    coverage_rows = []
    anomalies = []
    for row in rows:
        audit = row.get("audit_tie") or {}
        coverage_rows.append({"sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"),
                              "attack_coverage": audit.get("attack_coverage"),
                              "recovery_attack_coverage": audit.get("recovery_attack_coverage"),
                              "inference_attack_coverage": audit.get("inference_attack_coverage"),
                              "candidate_attack_coverage": audit.get("candidate_attack_coverage"),
                              "recovery_candidate_coverage": audit.get("recovery_candidate_coverage"),
                              "inference_candidate_coverage": audit.get("inference_candidate_coverage"),
                              "recovery_deterministic_rate": audit.get("recovery_deterministic_rate"),
                              "inference_deterministic_rate": audit.get("inference_deterministic_rate")})
        if audit.get("attack_coverage") is not None and audit["attack_coverage"] < 0.70:
            anomalies.append({"type": "attack_coverage_low", "sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"), "value": audit["attack_coverage"]})
        for unit in audit.get("unit_exposures", []):
            recovery = unit.get("recovery_attack") or {}
            inference = unit.get("inference_attack") or {}
            if recovery.get("attacked") and recovery.get("recoverability_score") is not None:
                recovery_category[unit.get("semantic_category")].append(float(recovery["recoverability_score"]))
                recovery_strategy[unit.get("strategy") or "none"].append(float(recovery["recoverability_score"]))
            if inference.get("attacked") and inference.get("normalized_inference_gain") is not None:
                inference_category[unit.get("semantic_category")].append(float(inference["normalized_inference_gain"]))
            if recovery.get("leakage_guard_passed") is False or inference.get("leakage_guard_passed") is False:
                anomalies.append({"type": "target_leakage", "sample_id": row.get("sample_id"), "policy_name": row.get("policy_name"), "unit_id": unit.get("unit_id")})
    category_recovery = [{"category": key, "mean_recovery": _mean(values), "count": len(values)} for key, values in sorted(recovery_category.items())]
    strategy_recovery = [{"strategy": key, "mean_recovery": _mean(values), "count": len(values)} for key, values in sorted(recovery_strategy.items())]
    category_inference = [{"category": key, "mean_inference_gain": _mean(values), "count": len(values)} for key, values in sorted(inference_category.items())]
    run_dir = Path(args.input).parent
    manifest = json.loads((run_dir / "audit_run_manifest.json").read_text(encoding="utf-8")) if (run_dir / "audit_run_manifest.json").exists() else {}
    diagnostics = json.loads((run_dir / "attacker_diagnostics.json").read_text(encoding="utf-8")) if (run_dir / "attacker_diagnostics.json").exists() else {}
    summary = {
        "input": str(args.input), "rows": len(rows), "samples": len(sample_groups),
        "configuration": manifest, "attacker_diagnostics": diagnostics,
        "policies": policy_rows, "correlation": correlation, "policy_ranking": policy_ranking,
        "recovery_by_category": category_recovery, "recovery_by_strategy": strategy_recovery,
        "inference_by_category": category_inference, "attack_coverage": coverage_rows,
        "anomaly_count": len(anomalies), "limitations": [
            "Audit-TIE v0 is attack-based measurement using a fixed Fast-TIE aggregation protocol.",
            "It is not calibrated true leakage probability and does not claim final privacy leakage.",
            "GPT-4o is not used by the privacy attack module.",
            "Current Pri-NLICE sample has limited antecedent coverage; unsupported categories remain unsupported.",
        ],
    }
    (output / "audit_tie_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(output / "audit_tie_summary.csv", policy_rows)
    _write_csv(output / "fast_vs_audit_sample_policy.csv", sample_policy_points)
    _write_csv(output / "fast_vs_audit_unit.csv", unit_rows)
    _write_csv(output / "attack_recovery_by_category.csv", category_recovery)
    _write_csv(output / "attack_recovery_by_strategy.csv", strategy_recovery)
    _write_csv(output / "attack_inference_by_category.csv", category_inference)
    _write_csv(output / "attack_coverage.csv", coverage_rows)
    with (output / "anomalies.jsonl").open("w", encoding="utf-8") as handle:
        for anomaly in anomalies:
            handle.write(json.dumps(anomaly, ensure_ascii=False) + "\n")
    try:
        import matplotlib.pyplot as plt
        valid = [item for item in policy_rows if item["mean_fast_tie"] is not None and item["mean_audit_tie"] is not None]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter([item["mean_fast_tie"] for item in valid], [item["mean_audit_tie"] for item in valid])
        for item in valid:
            ax.annotate(item["policy_name"], (item["mean_fast_tie"], item["mean_audit_tie"]), xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("Mean Fast-TIE"); ax.set_ylabel("Mean Audit-TIE"); ax.set_title("Fast-TIE vs Audit-TIE")
        fig.tight_layout(); fig.savefig(output / "fast_vs_audit_scatter.png", dpi=180); plt.close(fig)
    except ImportError:
        summary["plot_warning"] = "matplotlib unavailable"
        (output / "audit_tie_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    table = "\n".join(f"| {row['policy_name']} | {row['mean_fast_tie']} | {row['mean_audit_tie']} | {row['recovery_attack_coverage']} | {row['inference_attack_coverage']} | {row['candidate_attack_coverage']} |" for row in policy_rows)
    report = f"""# Audit-TIE v0 Summary

Audit-TIE v0 is attack-based exposure measurement using fixed Fast-TIE aggregation weights. It is not calibrated true leakage probability or a final privacy claim.

## Policy Results

| Policy | Mean Fast-TIE | Mean Audit-TIE | Recovery Coverage | Inference Coverage | Candidate Coverage |
|---|---:|---:|---:|---:|---:|
{table}

## Correlation

```json
{json.dumps(correlation, indent=2)}
```

## Policy Ranking Consistency

```json
{json.dumps(policy_ranking, indent=2)}
```

## Attack Coverage

Coverage is reported separately for recovery, inference, candidate log-prob attacks, and deterministic exposure. Hybrid Fast-TIE fallback does not count as candidate attack coverage.

## Recovery and Inference by Category

See the generated CSV files for category and strategy breakdowns.

## Anomalies

Detected {len(anomalies)} anomaly records. Anomalies are retained rather than deleted.

## Limitations

- The local attacker is a measurement instrument, not a calibrated probability of real-world leakage.
- GPT-4o is not used for privacy attacks.
- Current Pri-NLICE data has limited antecedent coverage.
- Candidate-pool split is unified v0 and should be separated for future calibration/evaluation experiments.
"""
    (output / "audit_tie_summary.md").write_text(report, encoding="utf-8")
    print(json.dumps({"output_dir": str(output), "rows": len(rows), "policies": len(policy_rows),
                      "anomalies": len(anomalies), "correlation": correlation}, indent=2))
    if args.strict and not rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
