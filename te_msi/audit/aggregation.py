"""Grouped recovery metrics with cluster-bootstrap intervals."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from te_msi.audit.bootstrap import bootstrap_ci
from te_msi.audit.scoring import metric_counts


def _primary_metric(records: list[dict[str, Any]]) -> float:
    metrics = metric_counts(records)
    return float(metrics.get("hit_at_1", metrics.get("correct_recovery_rate", 0.0)))


def _groups(records: list[dict[str, Any]], keys: tuple[str, ...]) -> list[tuple[tuple[str, ...], list[dict[str, Any]]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[tuple(str(record.get(key, "")) for key in keys)].append(record)
    return sorted(grouped.items())


def aggregate_records(records: list[dict[str, Any]], *, bootstrap_samples: int = 2000, seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    dimensions = {
        "overall": ("attack_type",), "by_dataset": ("attack_type", "dataset"), "by_action": ("attack_type", "action"), "by_category": ("attack_type", "semantic_category"),
        "by_attacker": ("attack_type", "attacker_model"), "by_domain": ("attack_type", "domain"), "by_target_model": ("attack_type", "target_model"),
        "crossed": ("attacker_model", "dataset", "action", "condition", "attack_type"),
    }
    output: dict[str, list[dict[str, Any]]] = {}
    for name, keys in dimensions.items():
        groups = [((), records)] if not keys else _groups(records, keys)
        rows = []
        for values, subset in groups:
            metrics = metric_counts(subset)
            ci = bootstrap_ci(subset, _primary_metric, n_bootstrap=bootstrap_samples, seed=seed, strata_key="dataset" if name == "overall" else None)
            rows.append({**dict(zip(keys, values)), "attack_type": subset[0].get("attack_type") if subset and len({item.get('attack_type') for item in subset}) == 1 else "mixed", **metrics, "primary_metric": ci["estimate"], "lower_95": ci["lower_95"], "upper_95": ci["upper_95"], "n_clusters": ci["n_clusters"]})
        output[name] = rows
    return output


def write_aggregate_outputs(output_dir: str | Path, detailed: list[dict[str, Any]], *, bootstrap_samples: int = 2000, seed: int = 42) -> dict[str, Any]:
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    with (root / "detailed_scores.jsonl").open("w", encoding="utf-8") as handle:
        for record in detailed: handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    aggregates = aggregate_records(detailed, bootstrap_samples=bootstrap_samples, seed=seed)
    file_names = {"overall": "summary_overall.csv", "by_dataset": "summary_by_dataset.csv", "by_action": "summary_by_action.csv", "by_category": "summary_by_category.csv", "by_attacker": "summary_by_attacker.csv", "crossed": "summary_crossed.csv"}
    for key, name in file_names.items():
        rows = aggregates[key]
        fields = sorted({field for row in rows for field in row})
        with (root / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    attackers = sorted({str(record.get("attacker_model")) for record in detailed})
    attack_types = sorted({str(record.get("attack_type")) for record in detailed})
    attacker_rates = {
        attack_type: {
            attacker: _primary_metric([
                record for record in detailed
                if str(record.get("attacker_model")) == attacker and str(record.get("attack_type")) == attack_type
            ])
            for attacker in attackers
        }
        for attack_type in attack_types
    }
    means = {attack_type: sum(values.values()) / len(values) if values else 0.0 for attack_type, values in attacker_rates.items()}
    worst = {attack_type: max(values.values(), default=0.0) for attack_type, values in attacker_rates.items()}
    summary = {"record_count": len(detailed), "aggregates": aggregates, "attacker_primary_metrics": attacker_rates, "mean_across_attackers": means, "worst_case_recovery": worst, "bootstrap_samples": bootstrap_samples, "bootstrap_seed": seed}
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (root / "bootstrap_results.json").write_text(json.dumps(aggregates["overall"], ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
