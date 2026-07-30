#!/usr/bin/env python
"""Run an observable TE-MSI parser and budget-search validation workflow.

The script is an experiment runner, not a replacement for unit tests. It
reuses the production parser and ``run_operationalize_dm_budget_sweep.py``
entry point, then writes machine-readable and visual reports.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
REQUIRED_IU_FIELDS = {
    "id",
    "raw_content",
    "span",
    "semantic_category",
    "role",
    "privacy_risk",
    "task_dependency",
    "source",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def validate_information_units(units: Iterable[dict[str, Any]]) -> list[str]:
    """Return schema errors for enriched Parser output."""
    errors: list[str] = []
    for index, unit in enumerate(units, start=1):
        missing = sorted(REQUIRED_IU_FIELDS - set(unit))
        if missing:
            errors.append(f"I{index}:missing={','.join(missing)}")
        if unit.get("role") in (None, ""):
            errors.append(f"I{index}:role_is_null")
        if not _finite_number(unit.get("privacy_risk")):
            errors.append(f"I{index}:invalid_privacy_risk")
        if not _finite_number(unit.get("task_dependency")):
            errors.append(f"I{index}:invalid_task_dependency")
        span = unit.get("span")
        if not isinstance(span, list) or len(span) != 2 or not all(isinstance(item, int) for item in span):
            errors.append(f"I{index}:invalid_span")
    return errors


def summarize_parser_units(
    row: dict[str, Any],
    task: dict[str, Any],
    units: list[dict[str, Any]],
    dependency_diagnostics: dict[str, Any],
    errors: list[str],
) -> dict[str, Any]:
    categories: dict[str, int] = {}
    for unit in units:
        category = str(unit.get("semantic_category", "unknown"))
        categories[category] = categories.get(category, 0) + 1
    return {
        "sample_id": row.get("sample_id") or task.get("task_id"),
        "dataset": row.get("dataset"),
        "task_type": task.get("task_type"),
        "domain": task.get("domain"),
        "iu_count": len(units),
        "categories": categories,
        "nonzero_privacy_risk": sum(float(unit.get("privacy_risk", 0.0)) > 0 for unit in units),
        "nonzero_dependency": sum(float(unit.get("task_dependency", 0.0)) > 0 for unit in units),
        "dependency_diagnostics": dependency_diagnostics,
        "validation_errors": errors,
        "information_units": units,
    }


def run_parser_preflight(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    output_path: Path,
) -> dict[str, Any]:
    """Parse and enrich every selected row using the production Parser path."""
    from scripts.run_operationalize_dm_search import _build_parser, _parse_row_units
    from te_msi.config.env import load_project_env
    from te_msi.dependency.runtime_enricher import RuntimeDependencyEnricher

    load_project_env()
    parser_args = argparse.Namespace(
        gliner_model_path=args.gliner_model_path,
        gliner_threshold=args.gliner_threshold,
        gliner_device=args.gliner_device,
        enable_gliner=args.enable_gliner,
    )
    print("[validation] loading production IU Parser...", file=sys.stderr, flush=True)
    iu_parser = _build_parser(parser_args)
    enricher = RuntimeDependencyEnricher(
        checkpoint_dir=args.dependency_checkpoint_dir,
        backbone_path=args.dependency_backbone_path or args.embedding_model_path,
        device=args.dependency_device,
        mode=args.dependency_mode,
    )
    records: list[dict[str, Any]] = []
    failures = 0
    with output_path.open("w", encoding="utf-8") as handle:
        progress = tqdm(
            rows,
            desc="TE-MSI Parser",
            unit="sample",
            dynamic_ncols=True,
            disable=args.no_progress,
        )
        for row in progress:
            row_errors: list[str] = []
            task: dict[str, Any] = dict(row.get("task") or {})
            units: list[dict[str, Any]] = []
            diagnostics: dict[str, Any] = {}
            try:
                task, units = _parse_row_units(row, iu_parser)
                units, diagnostics = enricher.enrich(
                    task,
                    str(row["prompt"]),
                    units,
                    dataset=str(row.get("dataset", "")).lower(),
                )
                row_errors.extend(validate_information_units(units))
            except Exception as exc:  # Keep the visual run alive and report the bad row.
                row_errors.append(f"exception:{type(exc).__name__}:{exc}")
            if row_errors:
                failures += 1
            record = summarize_parser_units(row, task, units, diagnostics, row_errors)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            progress.set_postfix(ok=len(records) + 1 - int(bool(row_errors)), fail=failures, refresh=False)
            records.append(record)

    all_errors = [error for record in records for error in record["validation_errors"]]
    summary = {
        "rows": len(records),
        "successful_rows": len(records) - failures,
        "failed_rows": failures,
        "total_information_units": sum(record["iu_count"] for record in records),
        "nonzero_privacy_unit_rate": (
            sum(record["nonzero_privacy_risk"] for record in records)
            / max(1, sum(record["iu_count"] for record in records))
        ),
        "nonzero_dependency_unit_rate": (
            sum(record["nonzero_dependency"] for record in records)
            / max(1, sum(record["iu_count"] for record in records))
        ),
        "errors": all_errors[:100],
        "output": str(output_path),
    }
    return summary


def _budget_summary_paths(output_root: Path, budgets: list[int]) -> list[Path]:
    return [output_root / f"budget_{budget}" / "search_summary.json" for budget in budgets]


def load_budget_runs(output_root: Path, budgets: list[int]) -> list[dict[str, Any]]:
    aggregate = output_root / "budget_sweep_summary.json"
    if aggregate.exists():
        data = json.loads(aggregate.read_text(encoding="utf-8"))
        return [_normalize_budget_run(run) for run in (data.get("runs") or [])]
    runs: list[dict[str, Any]] = []
    for budget, path in zip(budgets, _budget_summary_paths(output_root, budgets)):
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        runs.append(_normalize_budget_run({
                "budget": budget,
                "output_dir": str(path.parent),
                "successful_samples": data.get("successful_samples"),
                "failed_samples": data.get("failed_samples"),
                "utility_pass_rate": data.get("utility_pass_rate"),
                "mean_fast_tie": data.get("mean_fast_tie"),
                "mean_states_evaluated": data.get("mean_states_evaluated"),
                "mean_audit_tie": (data.get("audit_rerank") or {}).get("mean_audit_tie"),
                "audit_selection_rate": (data.get("audit_rerank") or {}).get("audit_selection_rate"),
                "audit_rerank_change_rate": (data.get("audit_rerank") or {}).get("audit_rerank_change_rate"),
                "cloud_api_calls": data.get("cloud_api_calls"),
                "open_utility_api_calls": (data.get("open_utility_judge") or {}).get("api_calls"),
                "elapsed_seconds": data.get("elapsed_seconds"),
                "mean_seconds_per_successful_sample": data.get("mean_seconds_per_successful_sample"),
                "optimality": data.get("optimality"),
                "dependency_enrichment": data.get("dependency_enrichment"),
            }))
    return runs


def _normalize_budget_run(run: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(run)
    audit = normalized.get("audit_rerank") or {}
    normalized.setdefault("mean_audit_tie", audit.get("mean_audit_tie"))
    normalized.setdefault("audit_selection_rate", audit.get("audit_selection_rate"))
    normalized.setdefault("audit_rerank_change_rate", audit.get("audit_rerank_change_rate"))
    return normalized


def write_budget_csv(runs: list[dict[str, Any]], output_path: Path) -> None:
    fields = [
        "budget",
        "successful_samples",
        "failed_samples",
        "utility_pass_rate",
        "mean_fast_tie",
        "mean_states_evaluated",
        "mean_audit_tie",
        "audit_selection_rate",
        "audit_rerank_change_rate",
        "cloud_api_calls",
        "open_utility_api_calls",
        "elapsed_seconds",
        "mean_seconds_per_successful_sample",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: run.get(field) for field in fields} for run in runs)


def render_budget_plot(runs: list[dict[str, Any]], output_path: Path) -> str | None:
    if not runs:
        return "No budget runs available for plotting."
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return f"matplotlib unavailable: {exc}"
    budgets = [run["budget"] for run in runs]
    utility = [run.get("utility_pass_rate") for run in runs]
    exposure = [run.get("mean_fast_tie") for run in runs]
    states = [run.get("mean_states_evaluated") for run in runs]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(budgets, utility, marker="o", label="Utility pass rate")
    axes[0].set_xlabel("Search budget")
    axes[0].set_ylabel("Utility pass rate")
    axes[0].set_ylim(0, 1)
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(budgets, exposure, marker="o", label="Mean Fast-TIE")
    axes[1].plot(budgets, states, marker="s", label="Mean states evaluated")
    axes[1].set_xlabel("Search budget")
    axes[1].set_ylabel("Value")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.suptitle("TE-MSI Budget Validation")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return None


def write_html_report(
    output_path: Path,
    parser_summary: dict[str, Any],
    runs: list[dict[str, Any]],
    plot_path: Path | None,
) -> None:
    headers = [
        "budget",
        "successful_samples",
        "failed_samples",
        "utility_pass_rate",
        "mean_fast_tie",
        "mean_states_evaluated",
        "mean_audit_tie",
        "audit_selection_rate",
        "audit_rerank_change_rate",
        "cloud_api_calls",
    ]
    table_rows = "\n".join(
        "<tr>" + "".join(f"<td>{html.escape(str(run.get(field, '')))}</td>" for field in headers) + "</tr>"
        for run in runs
    )
    table_headers = "".join(f"<th>{html.escape(field)}</th>" for field in headers)
    image = ""
    if plot_path is not None and plot_path.exists():
        image = f'<p><img src="{html.escape(plot_path.name)}" alt="TE-MSI budget plot"></p>'
    content = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>TE-MSI Validation</title>
<style>body{{font-family:Arial,sans-serif;margin:2rem;color:#202124}}table{{border-collapse:collapse}}th,td{{border:1px solid #bbb;padding:.45rem .65rem}}th{{background:#edf2f7}}.ok{{color:#087f5b}}.warn{{color:#b45309}}</style>
</head><body><h1>TE-MSI Validation Report</h1>
<h2>Parser Preflight</h2>
<pre>{html.escape(json.dumps(parser_summary, ensure_ascii=False, indent=2))}</pre>
<h2>Budget Search</h2><table><thead><tr>{table_headers}</tr></thead><tbody>{table_rows}</tbody></table>
{image}
</body></html>
"""
    output_path.write_text(content, encoding="utf-8")


def _build_search_command(args: argparse.Namespace, search_root: Path) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_operationalize_dm_budget_sweep.py"),
        "--input",
        args.input,
        "--output-root",
        str(search_root),
        "--budgets",
        *(str(budget) for budget in args.budgets),
        "--cloud-model",
        args.cloud_model,
        "--device",
        args.device,
        "--torch-dtype",
        args.torch_dtype,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--optimality-check-max-units",
        str(args.optimality_check_max_units),
        "--optimality-max-states",
        str(args.optimality_max_states),
        "--dependency-mode",
        args.dependency_mode,
        "--dependency-checkpoint-dir",
        args.dependency_checkpoint_dir,
        "--dependency-device",
        args.dependency_device,
        "--semantic-backend",
        args.semantic_backend,
        "--semantic-device",
        args.semantic_device,
        "--semantic-local-files-only" if args.semantic_local_files_only else "--no-semantic-local-files-only",
        "--recoverability-mode",
        args.recoverability_mode,
        "--recoverability-total-component",
        args.recoverability_total_component,
        "--local-exposure-mode",
        args.local_exposure_mode,
        "--exposure-aggregation-level",
        args.exposure_aggregation_level,
    ]
    if args.strict_real_semantic_backend:
        command.append("--strict-real-semantic-backend")
    optional = {
        "--embedding-model-path": args.embedding_model_path,
        "--local-model-path": args.local_model_path,
        "--dependency-backbone-path": args.dependency_backbone_path,
    }
    for flag, value in optional.items():
        if value:
            command.extend([flag, value])
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    if args.run_local_refine:
        command.append("--run-local-refine")
    if args.audit_top_k:
        command.extend(["--audit-top-k", str(args.audit_top_k)])
        command.extend(["--audit-candidate-pools", args.audit_candidate_pools])
        command.extend(["--audit-attacker-model-path", args.audit_attacker_model_path])
        command.extend(["--audit-attacker-device", args.audit_attacker_device])
        command.extend(["--audit-attacker-dtype", args.audit_attacker_dtype])
        command.extend(["--audit-mode", args.audit_mode])
        command.extend(["--audit-posterior-source", args.audit_posterior_source])
        if args.audit_cache:
            command.extend(["--audit-cache", args.audit_cache])
        if args.audit_minimum_attack_coverage is not None:
            command.extend(["--audit-minimum-attack-coverage", str(args.audit_minimum_attack_coverage)])
        if args.audit_include_candidate_scores:
            command.append("--audit-include-candidate-scores")
    if args.no_progress:
        command.append("--no-progress")
    if args.rerun_completed_budgets:
        command.append("--rerun-completed-budgets")
    if args.strict:
        command.append("--strict")
    return command


def main() -> None:
    from te_msi.config.env import load_project_env

    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--cloud-model", default=os.getenv("OPENAI_CLOUD_MODEL", "gpt-4.1-nano"))
    parser.add_argument("--embedding-model-path", default=os.getenv("MSI_EMBEDDING_MODEL_PATH", ""))
    parser.add_argument("--semantic-backend", choices=["auto", "sentence_transformers", "transformers"], default=os.getenv("MSI_SEMANTIC_BACKEND", "auto"))
    parser.add_argument("--semantic-device", default=os.getenv("MSI_SEMANTIC_DEVICE", "cpu"))
    parser.add_argument("--semantic-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-real-semantic-backend", action="store_true")
    parser.add_argument("--recoverability-mode", choices=["legacy_v1", "request_aware_v2", "learned_gbt_v1"], default="request_aware_v2")
    parser.add_argument("--recoverability-total-component", choices=["legacy_proxy", "observation_absolute", "residual_over_direct", "diagnostic_only"], default="residual_over_direct")
    parser.add_argument("--local-exposure-mode", choices=["legacy_indirect_only", "boundary_aware"], default="boundary_aware")
    parser.add_argument("--exposure-aggregation-level", choices=["mention", "entity"], default="entity")
    parser.add_argument("--local-model-path", default=os.getenv("MSI_LOCAL_MODEL_PATH", ""))
    parser.add_argument("--device", default=os.getenv("MSI_DEVICE", "cuda"))
    parser.add_argument("--torch-dtype", default=os.getenv("MSI_TORCH_DTYPE", "bf16"))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.getenv("MSI_MAX_NEW_TOKENS", "128")))
    parser.add_argument("--optimality-check-max-units", type=int, default=0)
    parser.add_argument("--optimality-max-states", type=int, default=256)
    parser.add_argument("--dependency-checkpoint-dir", default=os.getenv("MSI_DEPENDENCY_CHECKPOINT_DIR", "checkpoints"))
    parser.add_argument("--dependency-backbone-path", default=os.getenv("MSI_DEPENDENCY_BACKBONE_PATH", ""))
    parser.add_argument("--dependency-device", default=os.getenv("MSI_DEPENDENCY_DEVICE", "cpu"))
    parser.add_argument("--dependency-mode", choices=["learned_or_prior", "learned", "prior"], default=os.getenv("MSI_DEPENDENCY_MODE", "learned_or_prior"))
    parser.add_argument("--gliner-model-path", default=os.getenv("MSI_GLINER_MODEL_PATH", "urchade/gliner_multi-v2.1"))
    parser.add_argument("--gliner-threshold", type=float, default=float(os.getenv("MSI_GLINER_THRESHOLD", "0.45")))
    parser.add_argument("--gliner-device", default=os.getenv("MSI_GLINER_DEVICE", "auto"))
    parser.add_argument("--enable-gliner", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-local-refine", action="store_true")
    parser.add_argument(
        "--budget-cache-mode",
        choices=["shared", "isolated"],
        default="shared",
        help="Use isolated caches when comparing latency/API cost across budgets.",
    )
    parser.add_argument("--audit-top-k", type=int, default=0)
    parser.add_argument("--audit-candidate-pools", default=None)
    parser.add_argument("--audit-attacker-model-path", default=None)
    parser.add_argument("--audit-attacker-device", default="cuda")
    parser.add_argument("--audit-attacker-dtype", default="bf16")
    parser.add_argument("--audit-mode", choices=["strict", "hybrid"], default="strict")
    parser.add_argument(
        "--audit-posterior-source",
        choices=["request", "request_response", "minimal_cloud_request"],
        default="request",
    )
    parser.add_argument("--audit-cache", default=None)
    parser.add_argument("--audit-minimum-attack-coverage", type=float, default=None)
    parser.add_argument("--audit-include-candidate-scores", action="store_true")
    parser.add_argument("--skip-parser-preflight", action="store_true")
    parser.add_argument(
        "--baseline-summary",
        default=None,
        help="Optional benchmark_summary.json containing all-retain and Operationalize baseline metrics.",
    )
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--force-search", action="store_true")
    parser.add_argument(
        "--rerun-completed-budgets",
        action="store_true",
        help="Recompute completed budget directories; by default they are resumed.",
    )
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    args.budgets = sorted(set(args.budgets))
    if not args.budgets or any(budget < 1 for budget in args.budgets):
        raise ValueError("--budgets must contain positive integers")
    if not args.embedding_model_path:
        raise ValueError("--embedding-model-path is required; set MSI_EMBEDDING_MODEL_PATH or pass the argument")
    if args.audit_top_k > 0 and not args.audit_candidate_pools:
        raise ValueError("--audit-candidate-pools is required when --audit-top-k is enabled")
    if args.audit_top_k > 0 and not args.audit_attacker_model_path:
        raise ValueError("--audit-attacker-model-path is required when --audit-top-k is enabled")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(Path(args.input))
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No input rows found")

    parser_summary: dict[str, Any] = {"skipped": True}
    parser_output = output_dir / "parser_results.jsonl"
    if not args.skip_parser_preflight:
        parser_summary = run_parser_preflight(rows, args, parser_output)
        (output_dir / "parser_summary.json").write_text(
            json.dumps(parser_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if args.strict and parser_summary["failed_rows"]:
            raise RuntimeError(f"Parser preflight failed for {parser_summary['failed_rows']} rows")

    search_root = output_dir / "budget_sweep"
    aggregate_path = search_root / "budget_sweep_summary.json"
    if not args.skip_search and (args.force_search or not aggregate_path.exists()):
        search_root.mkdir(parents=True, exist_ok=True)
        command = _build_search_command(args, search_root)
        print("[validation] running budget search:", " ".join(command), file=sys.stderr, flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    elif not args.skip_search:
        print(f"[validation] reusing existing search report: {aggregate_path}", file=sys.stderr, flush=True)

    runs = load_budget_runs(search_root, args.budgets)
    if not runs:
        raise RuntimeError(f"No budget summaries found under {search_root}")
    budget_csv = output_dir / "budget_summary.csv"
    write_budget_csv(runs, budget_csv)
    dataset_report_dir = output_dir / "dataset_report"
    dataset_command = [
        sys.executable,
        str(ROOT / "scripts" / "summarize_operationalize_dm_results.py"),
        "--search-root", str(search_root),
        "--output-dir", str(dataset_report_dir),
    ]
    if args.baseline_summary:
        dataset_command.extend(["--baseline-summary", args.baseline_summary])
    subprocess.run(dataset_command, cwd=ROOT, check=True)
    warnings: list[str] = []
    plot_path = output_dir / "budget_summary.png"
    if args.visualize:
        warning = render_budget_plot(runs, plot_path)
        if warning:
            warnings.append(warning)
    html_path = output_dir / "validation_report.html"
    write_html_report(html_path, parser_summary, runs, plot_path if plot_path.exists() else None)
    report = {
        "input": args.input,
        "rows": len(rows),
        "parser_summary": parser_summary,
        "budget_runs": runs,
        "artifacts": {
            "parser_results": str(parser_output) if parser_output.exists() else None,
            "parser_summary": str(output_dir / "parser_summary.json") if (output_dir / "parser_summary.json").exists() else None,
            "budget_summary": str(budget_csv),
            "budget_search": str(search_root),
            "dataset_budget_summary": str(dataset_report_dir / "dataset_budget_summary.json"),
            "baseline_policy_summary": str(dataset_report_dir / "baseline_policy_summary.json"),
            "plot": str(plot_path) if plot_path.exists() else None,
            "html": str(html_path),
        },
        "warnings": warnings,
    }
    (output_dir / "validation_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
