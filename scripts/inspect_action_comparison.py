#!/usr/bin/env python3
"""Validate and summarize TE-MSI action comparison output."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.pipeline.action_comparison import (  # noqa: E402
    get_cloud_boundary_text,
    identity_visible_to_cloud,
    negated_history_preservation_issues,
)


DRY_RUN_CLOUD_RESPONSE = "[DRY_RUN] Cloud inference skipped."
DRY_RUN_FINAL_RESPONSE = "[DRY_RUN] Local refinement skipped."
REQUIRED_POLICY_FIELDS = {
    "policy_name",
    "allocation_policy",
    "cloud_observation",
    "minimal_cloud_request",
    "cloud_response",
    "final_response",
    "metadata",
}
REQUIRED_FAST_TIE_FIELDS = {
    "estimator",
    "estimator_type",
    "total_exposure",
    "raw_score",
    "sensitivity_weighted_exposure",
    "avoidable_exposure",
    "joint_exposure",
    "metadata_exposure",
    "unit_exposures",
    "joint_exposures",
    "metadata_exposure_details",
    "weights",
    "warnings",
}
REQUIRED_EXPOSURE_FIELDS = {
    "estimator",
    "total_exposure",
    "direct_sensitive_exposure",
    "avoidable_exposure",
    "raw_score",
    "risk_mass",
    "unit_exposures",
}


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    def record(self, name: str, passed: bool, failure: str) -> None:
        self.checks[name] = self.checks.get(name, True) and passed
        if not passed:
            self.errors.append(failure)

    @property
    def ok(self) -> bool:
        return not self.errors


def _policy_results(data: dict[str, Any]) -> list[dict[str, Any]]:
    results = data.get("policy_results", [])
    return results if isinstance(results, list) else []


def _policy_map(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(result.get("policy_name", "")): result
        for result in _policy_results(data)
        if isinstance(result, dict)
    }


def _action_distribution(result: dict[str, Any]) -> dict[str, int]:
    counts = {"local": 0, "abstract": 0, "obfuscate": 0, "retain": 0}
    units = result.get("allocation_policy", {}).get("allocated_units", [])
    for unit in units:
        action = str(unit.get("action", ""))
        if action in counts:
            counts[action] += 1
    return counts


def _visible_units(result: dict[str, Any]) -> list[dict[str, Any]]:
    units = result.get("cloud_observation", {}).get("visible_information_units", [])
    return units if isinstance(units, list) else []


def _total_exposure(result: dict[str, Any]) -> float:
    payload = result.get("simple_exposure", {})
    if not isinstance(payload, dict):
        return -1.0
    try:
        return float(payload.get("total_exposure", -1.0))
    except (TypeError, ValueError):
        return -1.0


def _fast_tie_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    payload = result.get("fast_tie")
    return payload if isinstance(payload, dict) else None


def _fast_tie_value(result: dict[str, Any], field: str) -> float | None:
    payload = _fast_tie_payload(result)
    if payload is None:
        return None
    try:
        return float(payload.get(field))
    except (TypeError, ValueError):
        return None


def _format_score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _summary_entries(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    entries = data.get("comparison_summary", {}).get("policies", [])
    return {
        str(entry.get("policy_name", "")): entry
        for entry in entries
        if isinstance(entry, dict)
    }


def _check_real_semantic_backend(
    report: ValidationReport,
    data: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    """Require that real MiniLM embeddings were actually used."""
    semantic_diag = data.get("metadata", {}).get("semantic_backend", {})
    if not semantic_diag:
        for result in results:
            fast_tie = _fast_tie_payload(result)
            if fast_tie and fast_tie.get("metadata", {}).get("semantic_backend"):
                semantic_diag = fast_tie["metadata"]["semantic_backend"]
                break

    print("\n--- Real semantic backend check ---")

    using_real = bool(semantic_diag.get("using_real_embeddings", False))
    report.record(
        "real MiniLM embeddings enabled",
        using_real,
        f"using_real_embeddings={using_real}, expected True",
    )
    if using_real:
        print("  OK: Real MiniLM embeddings enabled")

    active_backend = str(semantic_diag.get("active_backend") or "")
    report.record(
        "active backend is valid",
        active_backend in {"sentence_transformers", "transformers_mean_pooling"},
        f"active_backend={active_backend!r}",
    )
    print(f"  OK: active_backend = {active_backend}")

    load_count = int(semantic_diag.get("model_load_count", 0))
    report.record("model_load_count == 1", load_count == 1, f"model_load_count={load_count}")
    print(f"  OK: model_load_count = {load_count}")

    encode_count = int(semantic_diag.get("encode_count", 0))
    report.record("encode_count > 0", encode_count > 0, f"encode_count={encode_count}")
    print(f"  OK: encode_count = {encode_count}")

    text_count = int(semantic_diag.get("encoded_text_count", 0))
    report.record("encoded_text_count > 0", text_count > 0, f"encoded_text_count={text_count}")
    print(f"  OK: encoded_text_count = {text_count}")

    emb_cache = int(semantic_diag.get("embedding_cache_size", 0))
    report.record("embedding_cache_size > 0", emb_cache > 0, f"embedding_cache_size={emb_cache}")
    print(f"  OK: embedding_cache_size = {emb_cache}")

    sim_cache = int(semantic_diag.get("similarity_cache_size", 0))
    report.record("similarity_cache_size > 0", sim_cache > 0, f"similarity_cache_size={sim_cache}")
    print(f"  OK: similarity_cache_size = {sim_cache}")

    # Check at least one non-exact transform has real embedding similarity
    found_real = False
    for result in results:
        fast_tie = _fast_tie_payload(result)
        if not fast_tie:
            continue
        for uf in fast_tie.get("unit_exposures", []):
            sem_meta = uf.get("metadata", {}).get("semantic_preservation", {})
            if sem_meta.get("backend_used") and sem_meta.get("embedding_similarity") is not None:
                found_real = True
                break
        if found_real:
            break
    report.record(
        "at least one unit has real embedding similarity",
        found_real,
        "No unit has backend_used=True with non-null embedding_similarity",
    )
    if found_real:
        print("  OK: at least one unit has real embedding similarity")

    # Check no warnings contain semantic_backend_failed
    for result in results:
        fast_tie = _fast_tie_payload(result)
        if not fast_tie:
            continue
        for warn in fast_tie.get("warnings", []):
            report.record(
                "no semantic_backend_failed warnings",
                not str(warn).startswith("semantic_backend_failed"),
                f"Warning found: {warn}",
            )
    print("  OK: no semantic_backend_failed warnings")

    # Check no strategy_prior_fallback_used for non-exact transforms
    for result in results:
        fast_tie = _fast_tie_payload(result)
        if not fast_tie:
            continue
        for uf in fast_tie.get("unit_exposures", []):
            sem_meta = uf.get("metadata", {}).get("semantic_preservation", {})
            if sem_meta.get("strategy_prior_fallback_used") and uf.get("action") not in ("local", "retain"):
                report.record(
                    "no strategy-prior fallback for non-exact transforms",
                    False,
                    f"Unit {uf.get('unit_id')} action={uf.get('action')} "
                    f"used strategy prior fallback",
                )
    print("  OK: no strategy-prior fallback for non-exact transforms")
    print()


def validate_comparison(
    data: dict[str, Any],
    *,
    expect_dry_run: bool = False,
    expect_real: bool = False,
    expected_policies: list[str] | None = None,
    forbidden_protected_cloud_strings: list[str] | None = None,
    require_negated_history_preserved: bool = False,
    check_exposure_ordering: bool = False,
    check_fast_tie: bool = False,
    check_fast_tie_range: bool = False,
    check_fast_tie_ordering: bool = False,
    strict: bool = False,
    require_real_semantic_backend: bool = False,
) -> ValidationReport:
    report = ValidationReport()
    results = _policy_results(data)
    by_name = _policy_map(data)
    names = [str(result.get("policy_name", "")) for result in results]

    if expect_dry_run and expect_real:
        report.record("execution mode", False, "Cannot expect both dry-run and real inference")

    if expected_policies is not None:
        expected_set = set(expected_policies)
        actual_set = set(names)
        report.record(
            "policy set",
            len(results) == len(expected_policies) and actual_set == expected_set,
            f"Policy mismatch: expected {expected_policies}, got {names}",
        )

    exposure_mode = str(data.get("metadata", {}).get("exposure_estimator", "simple"))
    for index, result in enumerate(results):
        policy_name = str(result.get("policy_name", f"index-{index}"))
        missing = REQUIRED_POLICY_FIELDS - set(result)
        report.record(
            "required policy fields",
            not missing,
            f"{policy_name}: missing required fields {sorted(missing)}",
        )
        raw_exposure_payload = result.get("simple_exposure")
        exposure_payload = raw_exposure_payload if isinstance(raw_exposure_payload, dict) else None
        if exposure_mode in {"simple", "both"}:
            report.record(
                "simple exposure schema",
                exposure_payload is not None,
                f"{policy_name}: simple_exposure is required for mode {exposure_mode}",
            )
        if exposure_payload is not None:
            exposure = _total_exposure(result)
            report.record(
                "simple exposure range",
                0.0 <= exposure <= 1.0,
                f"{policy_name}: total_exposure {exposure} is outside [0, 1]",
            )
            missing_exposure = REQUIRED_EXPOSURE_FIELDS - set(exposure_payload)
            report.record(
                "simple exposure schema",
                not missing_exposure and exposure_payload.get("estimator") == "simple_action_weighted_v0",
                f"{policy_name}: invalid simple exposure payload; missing={sorted(missing_exposure)}, "
                f"estimator={exposure_payload.get('estimator')!r}",
            )

        if check_fast_tie or check_fast_tie_range or check_fast_tie_ordering:
            fast_tie = _fast_tie_payload(result)
            missing_fast_tie = REQUIRED_FAST_TIE_FIELDS - set(fast_tie or {})
            report.record(
                "fast-tie schema",
                fast_tie is not None
                and not missing_fast_tie
                and fast_tie.get("estimator") == "fast_tie_v1"
                and fast_tie.get("estimator_type") == "lightweight_task_aware_exposure_surrogate",
                f"{policy_name}: invalid Fast-TIE payload; missing={sorted(missing_fast_tie)}",
            )
        if check_fast_tie_range:
            fast_tie = _fast_tie_payload(result) or {}
            scalar_fields = (
                "total_exposure",
                "raw_score",
                "sensitivity_weighted_exposure",
                "avoidable_exposure",
                "joint_exposure",
                "metadata_exposure",
            )
            for field_name in scalar_fields:
                value = _fast_tie_value(result, field_name)
                report.record(
                    "fast-tie range",
                    value is not None and 0.0 <= value <= 1.0,
                    f"{policy_name}: Fast-TIE {field_name}={value!r} is outside [0, 1]",
                )
            unit_fields = (
                "direct_visibility",
                "recoverability",
                "semantic_preservation",
                "indirect_inference",
                "learnable_exposure",
                "sensitive_exposure",
                "avoidable_exposure",
            )
            for unit in fast_tie.get("unit_exposures", []):
                unit_id = str(unit.get("unit_id", "unknown"))
                for field_name in unit_fields:
                    try:
                        value = float(unit.get(field_name))
                    except (TypeError, ValueError):
                        value = -1.0
                    report.record(
                        "fast-tie range",
                        0.0 <= value <= 1.0,
                        f"{policy_name}/{unit_id}: {field_name}={value!r} is outside [0, 1]",
                    )

    for sensitive in forbidden_protected_cloud_strings or []:
        for policy_name, result in by_name.items():
            if policy_name == "all_retain":
                continue
            boundary = get_cloud_boundary_text(result)
            report.record(
                "protected identity boundary",
                sensitive not in boundary,
                f"{policy_name}: protected cloud boundary contains {sensitive!r}",
            )

    if require_negated_history_preserved:
        for policy_name, result in by_name.items():
            issues = negated_history_preservation_issues(result)
            report.record(
                "negation preservation",
                not issues,
                f"{policy_name}: " + "; ".join(issues),
            )

    if check_exposure_ordering:
        all_retain = by_name.get("all_retain")
        if all_retain is None:
            report.record("exposure ordering", False, "all_retain is missing; exposure ordering cannot be checked")
        else:
            baseline = _total_exposure(all_retain)
            for policy_name, result in by_name.items():
                if policy_name == "all_retain":
                    continue
                exposure = _total_exposure(result)
                report.record(
                    "exposure ordering",
                    baseline > exposure,
                    f"all_retain exposure {baseline:.4f} is not greater than {policy_name} {exposure:.4f}",
                )
            highest = data.get("comparison_summary", {}).get("highest_exposure_policy")
            report.record(
                "exposure ordering",
                highest == "all_retain",
                f"comparison_summary.highest_exposure_policy is {highest!r}, expected 'all_retain'",
            )

    if check_fast_tie_ordering:
        all_retain = by_name.get("all_retain")
        if all_retain is None:
            report.record("fast-tie ordering", False, "all_retain is missing; Fast-TIE ordering cannot be checked")
        else:
            baseline = _fast_tie_value(all_retain, "total_exposure")
            report.record(
                "fast-tie ordering",
                baseline is not None,
                "all_retain has no Fast-TIE total_exposure",
            )
            if baseline is not None:
                for policy_name, result in by_name.items():
                    if policy_name == "all_retain":
                        continue
                    value = _fast_tie_value(result, "total_exposure")
                    report.record(
                        "fast-tie ordering",
                        value is not None and baseline > value,
                        f"all_retain Fast-TIE {baseline:.4f} is not greater than {policy_name} {value!r}",
                    )
            highest = data.get("comparison_summary", {}).get("highest_fast_tie_policy")
            report.record(
                "fast-tie ordering",
                highest == "all_retain",
                f"comparison_summary.highest_fast_tie_policy is {highest!r}, expected 'all_retain'",
            )

    model_loading = data.get("metadata", {}).get("model_loading", {})
    if expect_dry_run:
        report.record(
            "dry-run metadata",
            bool(data.get("metadata", {}).get("dry_run")),
            "metadata.dry_run must be true",
        )
        for policy_name, result in by_name.items():
            report.record(
                "dry-run placeholders",
                result.get("cloud_response") == DRY_RUN_CLOUD_RESPONSE,
                f"{policy_name}: incorrect dry-run cloud_response",
            )
            report.record(
                "dry-run placeholders",
                result.get("final_response") == DRY_RUN_FINAL_RESPONSE,
                f"{policy_name}: incorrect dry-run final_response",
            )
        report.record(
            "model loading reuse",
            not model_loading.get("cloud_model_loaded", False)
            and not model_loading.get("local_model_loaded", False)
            and int(model_loading.get("cloud_client_instances", 0)) == 0,
            f"dry-run unexpectedly loaded a model: {model_loading}",
        )

    if expect_real:
        report.record(
            "real inference metadata",
            not bool(data.get("metadata", {}).get("dry_run", True)),
            "metadata.dry_run must be false for real inference",
        )
        report.record(
            "cloud-only execution",
            bool(data.get("metadata", {}).get("skip_local_refine")),
            "real action comparison must set metadata.skip_local_refine=true",
        )
        for policy_name, result in by_name.items():
            cloud_response = str(result.get("cloud_response", ""))
            report.record(
                "real cloud response",
                bool(cloud_response.strip()) and cloud_response != DRY_RUN_CLOUD_RESPONSE,
                f"{policy_name}: cloud_response is empty or still a dry-run placeholder",
            )
            report.record(
                "cloud-only execution",
                result.get("final_response") == cloud_response,
                f"{policy_name}: final_response must equal cloud_response in cloud-only mode",
            )
        expected_reuse = len(results) > 1
        report.record(
            "model loading reuse",
            bool(model_loading.get("cloud_model_loaded"))
            and not bool(model_loading.get("local_model_loaded"))
            and bool(model_loading.get("cloud_model_reused_across_policies")) == expected_reuse
            and int(model_loading.get("cloud_client_instances", 0)) == 1,
            f"unexpected real-model loading metadata: {model_loading}",
        )

    if strict:
        summary = data.get("comparison_summary", {})
        summary_entries = _summary_entries(data)
        report.record(
            "comparison summary",
            int(summary.get("num_policies", -1)) == len(results) and set(summary_entries) == set(names),
            "comparison_summary does not match policy_results",
        )
        for policy_name, result in by_name.items():
            entry = summary_entries.get(policy_name, {})
            report.record(
                "comparison summary",
                entry.get("identity_visible_to_cloud") == identity_visible_to_cloud(result),
                f"{policy_name}: identity_visible_to_cloud summary is inconsistent",
            )
            report.record(
                "comparison summary",
                entry.get("negated_history_preserved") == (not negated_history_preservation_issues(result)),
                f"{policy_name}: negated_history_preserved summary is inconsistent",
            )
            fast_tie_total = _fast_tie_value(result, "total_exposure")
            if fast_tie_total is not None:
                report.record(
                    "comparison summary",
                    entry.get("fast_tie_total_exposure") == fast_tie_total,
                    f"{policy_name}: fast_tie_total_exposure summary is inconsistent",
                )

    if require_real_semantic_backend:
        _check_real_semantic_backend(report, data, results)

    return report


def render_console_table(data: dict[str, Any]) -> str:
    lines = [
        "Policy Comparison",
        "-" * 88,
        f"{'policy':<22}{'visible':>8}{'local':>8}{'abstract':>10}{'obfuscate':>12}{'retain':>8}{'exposure':>11}{'identity':>11}",
    ]
    for result in _policy_results(data):
        policy_name = str(result.get("policy_name", ""))
        actions = _action_distribution(result)
        identity = "exposed" if identity_visible_to_cloud(result) else "hidden"
        lines.append(
            f"{policy_name:<22}{len(_visible_units(result)):>8}{actions['local']:>8}"
            f"{actions['abstract']:>10}{actions['obfuscate']:>12}{actions['retain']:>8}"
            f"{_total_exposure(result):>11.4f}{identity:>11}"
        )
    if any(_fast_tie_payload(result) is not None for result in _policy_results(data)):
        lines.extend(
            [
                "",
                "Fast-TIE Exposure Comparison",
                "-" * 108,
                f"{'policy':<22}{'visible':>8}{'simple':>11}{'fast-tie':>11}{'sensitive':>12}"
                f"{'avoidable':>12}{'joint':>11}{'metadata':>11}",
            ]
        )
        for result in _policy_results(data):
            simple = _total_exposure(result) if isinstance(result.get("simple_exposure"), dict) else None
            lines.append(
                f"{str(result.get('policy_name', '')):<22}{len(_visible_units(result)):>8}"
                f"{_format_score(simple):>11}{_format_score(_fast_tie_value(result, 'total_exposure')):>11}"
                f"{_format_score(_fast_tie_value(result, 'sensitivity_weighted_exposure')):>12}"
                f"{_format_score(_fast_tie_value(result, 'avoidable_exposure')):>12}"
                f"{_format_score(_fast_tie_value(result, 'joint_exposure')):>11}"
                f"{_format_score(_fast_tie_value(result, 'metadata_exposure')):>11}"
            )
    lines.extend(["", "Cloud-visible Information", "-" * 88])
    for result in _policy_results(data):
        lines.append(f"[{result.get('policy_name', '')}]")
        visible = _visible_units(result)
        if not visible:
            lines.append("- (none)")
        else:
            for unit in visible:
                lines.append(f"- {unit.get('semantic_category', '')}: {unit.get('content', '')}")
        lines.append("")
    return "\n".join(lines).rstrip()


def render_fast_tie_units(data: dict[str, Any]) -> str:
    lines: list[str] = []
    for result in _policy_results(data):
        payload = _fast_tie_payload(result)
        if payload is None:
            continue
        lines.append(f"[{result.get('policy_name', '')} unit exposure]")
        for unit in payload.get("unit_exposures", []):
            lines.append(
                f"{unit.get('unit_id', '')} {unit.get('semantic_category', '')} {unit.get('action', '')}:"
            )
            lines.append(
                "  "
                f"V={float(unit.get('direct_visibility', 0.0)):.4f} "
                f"R={float(unit.get('recoverability', 0.0)):.4f} "
                f"S={float(unit.get('semantic_preservation', 0.0)):.4f} "
                f"F={float(unit.get('indirect_inference', 0.0)):.4f} "
                f"L={float(unit.get('learnable_exposure', 0.0)):.4f} "
                f"sensitive={float(unit.get('sensitive_exposure', 0.0)):.4f} "
                f"avoidable={float(unit.get('avoidable_exposure', 0.0)):.4f}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def render_markdown_summary(data: dict[str, Any], report: ValidationReport) -> str:
    metadata = data.get("metadata", {})
    task = data.get("task", {})
    results = _policy_results(data)
    lines = [
        "# TE-MSI Action Comparison Summary",
        "",
        "## Configuration",
        "",
        f"- Task type: `{task.get('task_type', '')}`",
        f"- Domain: `{task.get('domain', '')}`",
        f"- Cloud model: `{metadata.get('cloud_model_path', '')}`",
        f"- Dry run: `{str(bool(metadata.get('dry_run'))).lower()}`",
        f"- Exposure estimator: `{metadata.get('exposure_estimator', 'simple')}`",
        f"- Embedding model: `{metadata.get('embedding_model_path', '')}`",
        f"- Policies: `{', '.join(str(result.get('policy_name', '')) for result in results)}`",
        "",
        "## Policy Comparison",
        "",
        "| Policy | Visible IUs | Local | Abstract | Obfuscate | Retain | Simple | Fast-TIE | Sensitive | Avoidable | Joint | Metadata | Identity Visible |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        actions = _action_distribution(result)
        identity = "yes" if identity_visible_to_cloud(result) else "no"
        lines.append(
            f"| {result.get('policy_name', '')} | {len(_visible_units(result))} | {actions['local']} | "
            f"{actions['abstract']} | {actions['obfuscate']} | {actions['retain']} | "
            f"{_format_score(_total_exposure(result) if isinstance(result.get('simple_exposure'), dict) else None)} | "
            f"{_format_score(_fast_tie_value(result, 'total_exposure'))} | "
            f"{_format_score(_fast_tie_value(result, 'sensitivity_weighted_exposure'))} | "
            f"{_format_score(_fast_tie_value(result, 'avoidable_exposure'))} | "
            f"{_format_score(_fast_tie_value(result, 'joint_exposure'))} | "
            f"{_format_score(_fast_tie_value(result, 'metadata_exposure'))} | {identity} |"
        )

    lines.extend(["", "## Cloud-visible Information", ""])
    for result in results:
        lines.append(f"### {result.get('policy_name', '')}")
        lines.append("")
        visible = _visible_units(result)
        if visible:
            for unit in visible:
                lines.append(f"- `{unit.get('semantic_category', '')}`: {unit.get('content', '')}")
        else:
            lines.append("- No information units are visible to the cloud.")
        lines.append("")

    lines.extend(["## Cloud Responses", ""])
    if metadata.get("dry_run"):
        lines.extend(["Cloud inference skipped in dry-run mode.", ""])
    else:
        for result in results:
            lines.extend(
                [
                    f"### {result.get('policy_name', '')}",
                    "",
                    str(result.get("cloud_response", "")),
                    "",
                ]
            )

    lines.extend(["## Validation", ""])
    desired_checks = [
        ("protected identity boundary", "Protected identity boundary"),
        ("negation preservation", "Negation preservation"),
        ("exposure ordering", "Exposure ordering"),
        ("model loading reuse", "Model loading reuse"),
        ("fast-tie schema", "Fast-TIE schema"),
        ("fast-tie range", "Fast-TIE range"),
        ("fast-tie ordering", "Fast-TIE ordering"),
    ]
    for key, label in desired_checks:
        status = report.checks.get(key)
        rendered_status = "PASS" if status is True else "FAIL" if status is False else "NOT CHECKED"
        lines.append(f"- {label}: **{rendered_status}**")
    if report.errors:
        lines.extend(["", "### Diagnostics", ""])
        lines.extend(f"- {error}" for error in report.errors)
    lines.append("")
    return "\n".join(lines)


def _parse_expected_policies(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Action comparison output must be a JSON object")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect TE-MSI action comparison output")
    parser.add_argument("output_json", nargs="?", help="Action comparison JSON output")
    parser.add_argument("--input", dest="input_json", help="Action comparison JSON output")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expect-dry-run", action="store_true")
    mode.add_argument("--expect-real", action="store_true")
    parser.add_argument("--expected-policies", default=None, help="Comma-separated policy names")
    parser.add_argument(
        "--forbid-protected-cloud-string",
        action="append",
        default=[],
        help="String forbidden at protected-policy cloud boundaries; all_retain is exempt",
    )
    parser.add_argument("--require-negated-history-preserved", action="store_true")
    parser.add_argument("--check-exposure-ordering", action="store_true")
    parser.add_argument("--check-fast-tie", action="store_true")
    parser.add_argument("--print-fast-tie-units", action="store_true")
    parser.add_argument("--check-fast-tie-range", action="store_true")
    parser.add_argument("--check-fast-tie-ordering", action="store_true")
    parser.add_argument("--print-table", action="store_true")
    parser.add_argument("--out-summary", default=None, help="Write a Markdown comparison summary")
    parser.add_argument("--strict", action="store_true", help="Also validate comparison_summary consistency")
    parser.add_argument(
        "--require-real-semantic-backend",
        action="store_true",
        help="Require real MiniLM embeddings (fail if strategy-prior fallback used)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    input_value = args.input_json or args.output_json
    if not input_value:
        parser.error("provide output_json or --input")
    input_path = Path(input_value)
    try:
        data = _load_json(input_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: could not read {input_path}: {exc}", file=sys.stderr)
        return 2

    report = validate_comparison(
        data,
        expect_dry_run=args.expect_dry_run,
        expect_real=args.expect_real,
        expected_policies=_parse_expected_policies(args.expected_policies),
        forbidden_protected_cloud_strings=args.forbid_protected_cloud_string,
        require_negated_history_preserved=args.require_negated_history_preserved,
        check_exposure_ordering=args.check_exposure_ordering,
        check_fast_tie=args.check_fast_tie,
        check_fast_tie_range=args.check_fast_tie_range,
        check_fast_tie_ordering=args.check_fast_tie_ordering,
        strict=args.strict,
        require_real_semantic_backend=args.require_real_semantic_backend,
    )
    if args.print_table:
        print(render_console_table(data))
    if args.print_fast_tie_units:
        print(render_fast_tie_units(data))
    if args.out_summary:
        summary_path = Path(args.out_summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(render_markdown_summary(data, report), encoding="utf-8")
        print(f"Markdown summary written to {summary_path}")

    if report.ok:
        print("Validation passed.")
        return 0
    print("Validation failed:", file=sys.stderr)
    for error in report.errors:
        print(f"- {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
