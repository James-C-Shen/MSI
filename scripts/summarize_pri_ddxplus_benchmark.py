#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.evaluation.utility_exposure_benchmark import aggregate_policy_results, find_anomalies, sample_pareto_rates


def _read(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Pri-NLICE Utility-Exposure benchmark")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--utility-field", choices=["local_utility_score", "formal_utility_score"], default="local_utility_score")
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    rows = _read(Path(args.input))
    if args.strict and not rows:
        raise SystemExit("No benchmark rows found")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    policies = aggregate_policy_results(rows, args.utility_field, args.bootstrap_repeats, args.seed)
    pareto_rates = sample_pareto_rates(rows, args.utility_field)
    for item in policies:
        item["pareto_frontier_rate"] = pareto_rates.get(item["policy_name"], 0.0)
    cohort_stats = {}
    for cohort_name, selected in {
        "privacy_augmented": [row for row in rows if row.get("cohort", {}).get("privacy_augmented")],
        "clinical_core": [row for row in rows if not row.get("cohort", {}).get("privacy_augmented")],
    }.items():
        cohort_stats[cohort_name] = aggregate_policy_results(selected, args.utility_field, 0, args.seed)
    anomalies = find_anomalies(rows, args.utility_field)
    run_dir = Path(args.input).parent
    run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8")) if (run_dir / "run_config.json").exists() else {}
    manifest = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8")) if (run_dir / "dataset_manifest.json").exists() else {}
    judge_diagnostics = json.loads((run_dir / "gpt4o_utility_diagnostics.json").read_text(encoding="utf-8")) if (run_dir / "gpt4o_utility_diagnostics.json").exists() else {}
    summary = {
        "configuration": run_config,
        "dataset_manifest": manifest,
        "utility_field": args.utility_field,
        "policies": policies,
        "cohorts": cohort_stats,
        "sample_pareto_frontier_rates": pareto_rates,
        "anomaly_count": len(anomalies),
        "gpt_judge_diagnostics": judge_diagnostics,
    }
    (output / "benchmark_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "benchmark_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        flat_keys = [key for key in policies[0] if key != "confidence_intervals_95"] if policies else []
        writer = csv.DictWriter(handle, fieldnames=flat_keys)
        writer.writeheader()
        for item in policies:
            writer.writerow({key: item.get(key) for key in flat_keys})
    pareto = [{"policy_name": item["policy_name"], "mean_fast_tie": item["mean_fast_tie"],
               "mean_utility": item["mean_utility"], "pareto_frontier": item["pareto_frontier"],
               "pareto_frontier_rate": item["pareto_frontier_rate"]} for item in policies]
    (output / "pareto_points.json").write_text(json.dumps(pareto, indent=2), encoding="utf-8")
    with (output / "pareto_points.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pareto[0]) if pareto else ["policy_name"])
        writer.writeheader(); writer.writerows(pareto)
    with (output / "anomalies.jsonl").open("w", encoding="utf-8") as handle:
        for item in anomalies:
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    try:
        import matplotlib.pyplot as plt
        valid = [item for item in pareto if item["mean_fast_tie"] is not None and item["mean_utility"] is not None]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter([item["mean_fast_tie"] for item in valid], [item["mean_utility"] for item in valid])
        for item in valid:
            ax.annotate(item["policy_name"], (item["mean_fast_tie"], item["mean_utility"]), xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("Mean Fast-TIE"); ax.set_ylabel("Mean Utility"); ax.set_title("TE-MSI Utility-Exposure Pareto")
        fig.tight_layout(); fig.savefig(output / "utility_exposure_pareto.png", dpi=180); plt.close(fig)
    except ImportError:
        print("[WARN] matplotlib unavailable; Pareto PNG was not generated", file=sys.stderr)
    table = "\n".join(
        f"| {p['policy_name']} | {p['mean_fast_tie']} | {p['mean_utility']} | {p['exposure_reduction_vs_all_retain']} | {p['utility_retention_vs_all_retain']} | {p['pareto_frontier']} |"
        for p in policies
    )
    report = f"""# Pri-Ddxplus_NLICE TE-MSI Benchmark

## Configuration

- Dataset: {manifest.get('source_dataset', 'wjwilliam/Pri-Ddxplus_NLICE')}
- Source file: {manifest.get('source_file', run_config.get('input'))}
- Sample count: {manifest.get('sample_count', len(set(row.get('sample_id') for row in rows)))}
- Policies: {', '.join(run_config.get('policies', []))}
- Cloud model: {run_config.get('cloud_model_path')}
- Embedding model: {run_config.get('embedding_model_path')}
- Fast-TIE version/hash: {run_config.get('fast_tie_config_version')} / {run_config.get('fast_tie_config_sha256')}
- Utility version/hash: {run_config.get('utility_config_version')} / {run_config.get('utility_config_sha256')}
- GPT Judge model: {run_config.get('gpt_judge_model')}
- Judge input mode: {run_config.get('judge_input_mode', 'safe')}

## Dataset Distribution

```json
{json.dumps(manifest.get('distributions', {}), ensure_ascii=False, indent=2)}
```

## Exposure Results

| Policy | Mean Fast-TIE | Mean Utility | Exposure Reduction | Utility Retention | Pareto |
|---|---:|---:|---:|---:|---|
{table}

## Utility Results

The selected aggregate field is `{args.utility_field}`. Gold diagnosis accuracy has priority over reference similarity.

## Utility Retention

Reported relative to `all_retain`; undefined when the reference utility is near zero.

## Exposure Reduction

Computed as `1 - policy_mean_fast_tie / all_retain_mean_fast_tie`.

## Pareto Frontier

Sample-level frontier rates: `{json.dumps(pareto_rates, ensure_ascii=False)}`.

## Identity-Augmented Cohort

Identity-augmented and clinical-core cohorts are reported separately in `benchmark_summary.json`.

## GPT Judge Diagnostics

GPT judging is optional and is performed only by the independent post-processing script.

```json
{json.dumps(judge_diagnostics, ensure_ascii=False, indent=2)}
```

## Failure and Anomaly Analysis

Detected {len(anomalies)} anomaly records. See `anomalies.jsonl`; records are retained rather than deleted.

## Limitations

1. Fast-TIE is a lightweight surrogate, not a measured attack success rate.
2. GPT-4o Judge is not a replacement for human evaluation.
3. The all-retain reference answer can itself be incorrect.
4. Diagnosis matching depends on answer extraction rules.
5. Public dataset prompts do not represent real patient data.
6. Identity augmentation is synthetic and task-irrelevant.
7. Without real recovery attacks, this benchmark does not claim actual attack success rates.
"""
    (output / "benchmark_summary.md").write_text(report, encoding="utf-8")
    print(json.dumps({"rows": len(rows), "policies": len(policies), "anomalies": len(anomalies), "output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
