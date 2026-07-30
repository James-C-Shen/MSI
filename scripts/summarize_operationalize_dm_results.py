"""Create per-dataset search and baseline metrics for Operationalize-DM experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _search_utility(row: dict[str, Any]) -> float | None:
    utility = row.get("utility") or {}
    value = utility.get("utility", utility.get("formal_utility_score"))
    return float(value) if value is not None else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _baseline_lookup(path: Path | None) -> dict[str, tuple[float | None, float | None]]:
    if path is None or not path.exists():
        return {}
    summary = json.loads(path.read_text(encoding="utf-8"))
    lookup: dict[str, tuple[float | None, float | None]] = {}
    for dataset, policies in (summary.get("dataset_policy_summary") or {}).items():
        retain = policies.get("all_retain") or {}
        lookup[str(dataset)] = (
            float(retain["mean_fast_tie"]) if retain.get("mean_fast_tie") is not None else None,
            float(retain["mean_utility"]) if retain.get("mean_utility") is not None else None,
        )
    return lookup


def _baseline_records(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    summary = json.loads(path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for dataset, policies in (summary.get("dataset_policy_summary") or {}).items():
        for policy_name, metrics in policies.items():
            records.append({
                "dataset": str(dataset),
                "policy_name": str(policy_name),
                "rows": metrics.get("rows"),
                "mean_fast_tie": metrics.get("mean_fast_tie"),
                "mean_utility": metrics.get("mean_utility"),
                "exposure_reduction_vs_all_retain": metrics.get("exposure_reduction_vs_all_retain"),
                "utility_retention_vs_all_retain": metrics.get("utility_retention_vs_all_retain"),
            })
    return records


def _ratio(value: float | None, reference: float | None) -> float | None:
    if value is None or reference in (None, 0.0):
        return None
    return value / reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-root", required=True, help="Directory containing budget_<N>/search_results.jsonl")
    parser.add_argument("--baseline-summary", default=None, help="benchmark_summary.json from the baseline run")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    search_root = Path(args.search_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = _baseline_lookup(Path(args.baseline_summary) if args.baseline_summary else None)
    baseline_records = _baseline_records(Path(args.baseline_summary) if args.baseline_summary else None)
    records: list[dict[str, Any]] = []
    for path in sorted(
        search_root.glob("budget_*/search_results.jsonl"),
        key=lambda item: int(item.parent.name.split("_", 1)[1]),
    ):
        budget = int(path.parent.name.split("_", 1)[1])
        rows = _read_jsonl(path)
        datasets = sorted({str(row.get("dataset", "unknown")) for row in rows})
        for dataset in datasets:
            subset = [row for row in rows if str(row.get("dataset", "unknown")) == dataset]
            statuses = [str(row.get("msi_status") or "unevaluated") for row in subset]
            msi_rows = [
                row for row, status in zip(subset, statuses)
                if status in {"exact", "approximate"} and isinstance(row.get("msi_representation"), dict)
            ]
            fallback_rows = [
                row for row, status in zip(subset, statuses)
                if status in {"infeasible", "unevaluated"}
                and isinstance(row.get("fallback_policy"), dict)
            ]
            fast_values = [
                float((row.get("fast_tie") or {}).get("total_exposure"))
                for row in subset
                if (row.get("fast_tie") or {}).get("total_exposure") is not None
            ]
            utility_values = [value for row in subset if (value := _search_utility(row)) is not None]
            audit_values = [
                float((row.get("audit_tie") or {}).get("total_exposure"))
                for row in subset
                if (row.get("audit_tie") or {}).get("total_exposure") is not None
            ]
            mean_fast = _mean(fast_values)
            mean_utility = _mean(utility_values)
            baseline_fast, baseline_utility = baseline.get(dataset, (None, None))
            records.append({
                "budget": budget,
                "dataset": dataset,
                "rows": len(subset),
                "total_samples": len(subset),
                "exact_msi_count": statuses.count("exact"),
                "approximate_msi_count": statuses.count("approximate"),
                "infeasible_count": statuses.count("infeasible"),
                "unevaluated_count": statuses.count("unevaluated"),
                "end_task_evaluated_count": sum(
                    status in {"exact", "approximate", "infeasible"} for status in statuses
                ),
                "feasible_rate_among_end_task_evaluated": _mean([
                    float(status in {"exact", "approximate"})
                    for status in statuses
                    if status in {"exact", "approximate", "infeasible"}
                ]),
                "mean_msi_tie": _mean([
                    float(row["msi_representation"]["total_exposure"]) for row in msi_rows
                ]),
                "mean_msi_utility": _mean([
                    float(row["msi_representation"]["utility"]) for row in msi_rows
                ]),
                "mean_msi_support_size": _mean([
                    float(row["msi_representation"]["support_size"]) for row in msi_rows
                ]),
                "mean_fallback_tie": _mean([
                    float(row["fallback_policy"]["exposure"]["total_exposure"])
                    for row in fallback_rows
                    if (row["fallback_policy"].get("exposure") or {}).get("total_exposure") is not None
                ]),
                "mean_fallback_utility": _mean([
                    float(row["fallback_policy"]["utility"]["utility"])
                    for row in fallback_rows
                    if (row["fallback_policy"].get("utility") or {}).get("utility") is not None
                ]),
                "mean_fast_tie": mean_fast,
                "mean_audit_tie": _mean(audit_values),
                "audit_tie_rows": len(audit_values),
                "mean_utility": mean_utility,
                "utility_pass_rate": _mean([
                    float(bool((row.get("utility") or {}).get("passed"))) for row in subset
                ]),
                "all_retain_mean_fast_tie": baseline_fast,
                "all_retain_mean_utility": baseline_utility,
                "exposure_reduction_vs_all_retain": (
                    1.0 - mean_fast / baseline_fast
                    if mean_fast is not None and baseline_fast not in (None, 0.0)
                    else None
                ),
                "utility_retention_vs_all_retain": _ratio(mean_utility, baseline_utility),
                "audit_rerank_change_rate": _mean([
                    float((row.get("audit_rerank") or {}).get("selected_fast_tie_rank", 1) > 1)
                    for row in subset
                    if (row.get("audit_rerank") or {}).get("selected_fast_tie_rank") is not None
                ]),
                "utility_failure_count": sum(
                    not bool((row.get("utility") or {}).get("passed")) for row in subset
                ),
            })

    json_path = output_dir / "dataset_budget_summary.json"
    csv_path = output_dir / "dataset_budget_summary.csv"
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fieldnames = list(records[0]) if records else ["budget", "dataset"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    baseline_json = output_dir / "baseline_policy_summary.json"
    baseline_csv = output_dir / "baseline_policy_summary.csv"
    baseline_json.write_text(json.dumps(baseline_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    baseline_fields = list(baseline_records[0]) if baseline_records else ["dataset", "policy_name"]
    with baseline_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=baseline_fields)
        writer.writeheader()
        writer.writerows(baseline_records)
    print(json.dumps({
        "rows": len(records),
        "baseline_rows": len(baseline_records),
        "output_dir": str(output_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
