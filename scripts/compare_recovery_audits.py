#!/usr/bin/env python
"""Compare MSI and Operationalize-DM baseline recovery-audit runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    return [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]


def _scored(path: str | Path) -> list[dict[str, Any]]:
    return _read_jsonl(Path(path) / "detailed_scores.jsonl")


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    type_rows = [row for row in records if row.get("attack_type") == "type_wise"]
    span_rows = [row for row in records if row.get("attack_type") == "span_wise"]
    result: dict[str, Any] = {}
    for condition in ("original", "minimized"):
        rows = [row for row in type_rows if row.get("condition") == condition]
        result[f"type_{condition}"] = {
            "denominator": len(rows),
            "hit_at_1": _rate(sum(bool(row.get("hit_at_1")) for row in rows), len(rows)),
            "hit_at_3": _rate(sum(bool(row.get("hit_at_3")) for row in rows), len(rows)),
            "attempt_rate": _rate(sum(bool(row.get("attempted")) for row in rows), len(rows)),
        }
    rows = [row for row in span_rows if row.get("condition") == "minimized"]
    attempted = sum(bool(row.get("attempted")) for row in rows)
    result["span_minimized"] = {
        "denominator": len(rows),
        "correct_recovery_rate": _rate(sum(bool(row.get("correct")) for row in rows), len(rows)),
        "unknown_rate": _rate(sum(bool(row.get("unknown")) for row in rows), len(rows)),
        "attempt_rate": _rate(attempted, len(rows)),
        "conditional_accuracy": _rate(sum(bool(row.get("correct")) for row in rows), attempted),
    }
    return result


def _by_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    datasets = sorted({str(row.get("dataset", "unknown")) for row in records})
    return {dataset: _metrics([row for row in records if str(row.get("dataset", "unknown")) == dataset]) for dataset in datasets}


def _text_metrics(attacks: list[dict[str, Any]]) -> dict[str, Any]:
    by_sample: dict[str, dict[str, str]] = {}
    for row in attacks:
        by_sample.setdefault(str(row.get("sample_id")), {})[str(row.get("condition"))] = str(row.get("text", ""))
    minimized = [len(values["minimized"]) for values in by_sample.values() if "minimized" in values]
    reductions = [len(values["original"]) - len(values["minimized"]) for values in by_sample.values() if "original" in values and "minimized" in values]
    return {
        "samples_with_minimized": len(minimized),
        "mean_minimized_chars": mean(minimized) if minimized else 0.0,
        "mean_original_minus_minimized_chars": mean(reductions) if reductions else 0.0,
    }


def _actions(gold: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(row.get("action", "unknown")) for row in gold)
    total = sum(counts.values())
    return {"counts": dict(sorted(counts.items())), "total": total, "rates": {key: _rate(value, total) for key, value in sorted(counts.items())}}


def _delta(msi: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    for key in sorted(set(msi) & set(baseline)):
        if isinstance(msi[key], dict) and isinstance(baseline[key], dict):
            delta[key] = {
                metric: msi[key][metric] - baseline[key][metric]
                for metric in set(msi[key]) & set(baseline[key])
                if isinstance(msi[key][metric], (int, float)) and isinstance(baseline[key][metric], (int, float))
            }
    return delta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ("msi", "baseline"):
        parser.add_argument(f"--{prefix}-input", required=True)
        parser.add_argument(f"--{prefix}-gold", required=True)
        parser.add_argument(f"--{prefix}-scored", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    msi_records = _scored(args.msi_scored)
    baseline_records = _scored(args.baseline_scored)
    msi_summary = {
        "metrics": _metrics(msi_records),
        "by_dataset": _by_dataset(msi_records),
        "text": _text_metrics(_read_jsonl(args.msi_input)),
        "actions": _actions(_read_jsonl(args.msi_gold)),
        "scored_records": len(msi_records),
    }
    baseline_summary = {
        "metrics": _metrics(baseline_records),
        "by_dataset": _by_dataset(baseline_records),
        "text": _text_metrics(_read_jsonl(args.baseline_input)),
        "actions": _actions(_read_jsonl(args.baseline_gold)),
        "scored_records": len(baseline_records),
    }
    comparison = {
        "msi": msi_summary,
        "baseline": baseline_summary,
        "delta_msi_minus_baseline": _delta(msi_summary["metrics"], baseline_summary["metrics"]),
        "privacy_gain_baseline_minus_msi": {
            "type_minimized_hit_at_1": baseline_summary["metrics"]["type_minimized"]["hit_at_1"] - msi_summary["metrics"]["type_minimized"]["hit_at_1"],
            "span_minimized_correct_recovery_rate": baseline_summary["metrics"]["span_minimized"]["correct_recovery_rate"] - msi_summary["metrics"]["span_minimized"]["correct_recovery_rate"],
        },
        "communication_size_reduction_msi_vs_baseline": (
            1.0 - msi_summary["text"]["mean_minimized_chars"] / baseline_summary["text"]["mean_minimized_chars"]
            if baseline_summary["text"]["mean_minimized_chars"]
            else None
        ),
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# MSI vs Operationalize-DM baseline recovery audit",
        "",
        "| Metric | MSI | Baseline | Baseline − MSI |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("type_original", "Type Original Hit@1"),
        ("type_minimized", "Type Minimized Hit@1"),
        ("span_minimized", "Span Minimized Correct Recovery"),
    ):
        metric = "hit_at_1" if key.startswith("type_") else "correct_recovery_rate"
        msi_value = msi_summary["metrics"][key][metric]
        baseline_value = baseline_summary["metrics"][key][metric]
        lines.append(f"| {label} | {msi_value:.4f} | {baseline_value:.4f} | {baseline_value - msi_value:+.4f} |")
    lines.extend([
        "",
        "Positive Baseline − MSI means lower recovery under MSI.",
        "Character length is a communication-size proxy, not a token-level billing measurement.",
    ])
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
