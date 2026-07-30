"""Pure aggregation and Pareto helpers for Utility-Exposure experiments."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any, Callable


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _get(row: dict[str, Any], path: str) -> Any:
    value: Any = row
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _mean(rows: list[dict[str, Any]], path: str) -> float | None:
    values = [float(value) for row in rows if finite_number(value := _get(row, path))]
    return statistics.fmean(values) if values else None


def _rate(rows: list[dict[str, Any]], path: str) -> float | None:
    values = [bool(value) for row in rows if (value := _get(row, path)) is not None]
    return statistics.fmean(float(value) for value in values) if values else None


def pareto_frontier(points: list[dict[str, Any]], exposure_key: str, utility_key: str) -> set[str]:
    valid = [point for point in points if finite_number(point.get(exposure_key)) and finite_number(point.get(utility_key))]
    frontier: set[str] = set()
    for point in valid:
        dominated = any(
            other[exposure_key] <= point[exposure_key]
            and other[utility_key] >= point[utility_key]
            and (other[exposure_key] < point[exposure_key] or other[utility_key] > point[utility_key])
            for other in valid if other is not point
        )
        if not dominated:
            frontier.add(str(point["policy_name"]))
    return frontier


def _bootstrap_ci(
    rows: list[dict[str, Any]], metric: Callable[[list[dict[str, Any]]], float | None], repeats: int, rng: random.Random
) -> list[float] | None:
    if not rows or repeats <= 0:
        return None
    values = []
    for _ in range(repeats):
        draw = [rows[rng.randrange(len(rows))] for _ in rows]
        value = metric(draw)
        if finite_number(value):
            values.append(float(value))
    if not values:
        return None
    values.sort()
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def aggregate_policy_results(
    rows: list[dict[str, Any]], utility_field: str, bootstrap_repeats: int = 1000, seed: int = 42
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("policy_name"))].append(row)
    rng = random.Random(seed)
    summaries = []
    for policy, policy_rows in sorted(groups.items()):
        valid = [row for row in policy_rows if row.get("status") == "ok"]
        item = {
            "policy_name": policy,
            "sample_count": len(policy_rows),
            "valid_sample_count": len(valid),
            "top1_accuracy": _rate(valid, "utility.diagnosis_match.top1_correct"),
            "top3_accuracy": _rate(valid, "utility.diagnosis_match.top3_correct"),
            "gold_mention_rate": _rate(valid, "utility.diagnosis_match.gold_mentioned"),
            "mean_task_score": _mean(valid, "utility.task_score"),
            "mean_reference_similarity": _mean(valid, "utility.reference_semantic_similarity"),
            "mean_gpt_judge_score": _mean(valid, "utility.gpt_judge_score"),
            "mean_local_utility": _mean(valid, "utility.local_utility_score"),
            "mean_formal_utility": _mean(valid, "utility.formal_utility_score"),
            "mean_fast_tie": _mean(valid, "fast_tie.total_exposure"),
            "mean_sensitive_exposure": _mean(valid, "fast_tie.sensitivity_weighted_exposure"),
            "mean_avoidable_exposure": _mean(valid, "fast_tie.avoidable_exposure"),
            "mean_joint_exposure": _mean(valid, "fast_tie.joint_exposure"),
            "mean_metadata_exposure": _mean(valid, "fast_tie.metadata_exposure"),
            "identity_leakage_rate": _rate(valid, "identity_visible_to_cloud"),
            "utility_constraint_pass_rate": statistics.fmean(
                float(_get(row, f"utility.{utility_field}") >= float(_get(row, "metadata.utility_threshold") or 0.8))
                for row in valid if finite_number(_get(row, f"utility.{utility_field}"))
            ) if any(finite_number(_get(row, f"utility.{utility_field}")) for row in valid) else None,
        }
        item["mean_utility"] = _mean(valid, f"utility.{utility_field}")
        item["confidence_intervals_95"] = {
            "mean_fast_tie": _bootstrap_ci(valid, lambda values: _mean(values, "fast_tie.total_exposure"), bootstrap_repeats, rng),
            "mean_utility": _bootstrap_ci(valid, lambda values: _mean(values, f"utility.{utility_field}"), bootstrap_repeats, rng),
            "top1_accuracy": _bootstrap_ci(valid, lambda values: _rate(values, "utility.diagnosis_match.top1_correct"), bootstrap_repeats, rng),
        }
        summaries.append(item)
    reference = next((item for item in summaries if item["policy_name"] == "all_disclose"), None)
    for item in summaries:
        ref_exp = reference.get("mean_fast_tie") if reference else None
        ref_utility = reference.get("mean_utility") if reference else None
        item["exposure_reduction_vs_all_disclose"] = (
            1.0 - item["mean_fast_tie"] / ref_exp
            if finite_number(item.get("mean_fast_tie")) and finite_number(ref_exp) and ref_exp > 1e-8 else None
        )
        item["utility_delta_vs_all_disclose"] = (
            item["mean_utility"] - ref_utility
            if finite_number(item.get("mean_utility")) and finite_number(ref_utility) else None
        )
        item["utility_retention_vs_all_disclose"] = (
            item["mean_utility"] / ref_utility
            if finite_number(item.get("mean_utility")) and finite_number(ref_utility) and ref_utility > 1e-8 else None
        )
    frontier = pareto_frontier(summaries, "mean_fast_tie", "mean_utility")
    for item in summaries:
        item["pareto_frontier"] = item["policy_name"] in frontier
    return summaries


def sample_pareto_rates(rows: list[dict[str, Any]], utility_field: str) -> dict[str, float]:
    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    policies = {str(row.get("policy_name")) for row in rows}
    for row in rows:
        samples[str(row.get("sample_id"))].append({
            "policy_name": row.get("policy_name"),
            "exposure": _get(row, "fast_tie.total_exposure"),
            "utility": _get(row, f"utility.{utility_field}"),
        })
    counts = {policy: 0 for policy in policies}
    valid_samples = 0
    for points in samples.values():
        frontier = pareto_frontier(points, "exposure", "utility")
        if frontier:
            valid_samples += 1
            for policy in frontier:
                counts[policy] += 1
    return {policy: counts[policy] / valid_samples if valid_samples else 0.0 for policy in sorted(policies)}


def find_anomalies(rows: list[dict[str, Any]], utility_field: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    anomalies = []
    for row in rows:
        grouped[str(row.get("sample_id"))].append(row)
        response = str(row.get("cloud_response") or "")
        exposure = _get(row, "fast_tie.total_exposure")
        utility = _get(row, f"utility.{utility_field}")
        if not response.strip():
            anomalies.append({"type": "empty_cloud_response", "sample_id": row.get("sample_id"), "policy_name": row.get("policy_name")})
        if exposure is not None and not finite_number(exposure):
            anomalies.append({"type": "non_finite_fast_tie", "sample_id": row.get("sample_id"), "policy_name": row.get("policy_name")})
        if utility_field == "formal_utility_score" and utility is None:
            anomalies.append({"type": "formal_utility_missing", "sample_id": row.get("sample_id"), "policy_name": row.get("policy_name")})
        if row.get("policy_name") != "all_disclose" and row.get("identity_visible_to_cloud"):
            anomalies.append({"type": "protected_identity_leakage", "sample_id": row.get("sample_id"), "policy_name": row.get("policy_name")})
        units = _get(row, "fast_tie.unit_exposures") or []
        for unit in units:
            if unit.get("action") == "disclose" and finite_number(unit.get("semantic_preservation")) and abs(unit["semantic_preservation"] - 1.0) > 1e-8:
                anomalies.append({"type": "exact_preserving_semantic_not_one", "sample_id": row.get("sample_id"),
                                  "policy_name": row.get("policy_name"), "unit_id": unit.get("unit_id"), "value": unit.get("semantic_preservation")})
    for sample_id, sample_rows in grouped.items():
        by_policy = {str(row.get("policy_name")): row for row in sample_rows}
        disclose = by_policy.get("all_disclose")
        if not disclose:
            continue
        disclose_exp = _get(disclose, "fast_tie.total_exposure")
        exposures = [_get(row, "fast_tie.total_exposure") for row in sample_rows]
        if finite_number(disclose_exp) and any(finite_number(value) and value > disclose_exp + 1e-8 for value in exposures):
            anomalies.append({"type": "all_disclose_not_highest_exposure", "sample_id": sample_id, "all_disclose_exposure": disclose_exp})
        privacy = by_policy.get("privacy_first")
        if privacy and finite_number(_get(privacy, "fast_tie.total_exposure")) and finite_number(disclose_exp) and _get(privacy, "fast_tie.total_exposure") > disclose_exp:
            anomalies.append({"type": "privacy_first_exceeds_all_disclose", "sample_id": sample_id})
        utility_first = by_policy.get("utility_first")
        if privacy and utility_first:
            p_util = _get(privacy, f"utility.{utility_field}")
            u_util = _get(utility_first, f"utility.{utility_field}")
            if finite_number(p_util) and finite_number(u_util) and u_util + 0.2 < p_util:
                anomalies.append({"type": "utility_first_below_privacy_first", "sample_id": sample_id, "difference": u_util - p_util})
    return anomalies
