#!/usr/bin/env python3
"""Check acceptance criteria for the Fast-TIE direct-visibility revision.

This script validates:
1. Action-comparison JSON produced by scripts/run_action_comparison.py
2. Optional search JSONL produced by scripts/run_operationalize_dm_search.py

It uses only the Python standard library.

Examples:
    python scripts/check_direct_visibility_acceptance.py \
        --comparison outputs/direct_visibility_acceptance/action_comparison.json

    python scripts/check_direct_visibility_acceptance.py \
        --comparison outputs/direct_visibility_acceptance/action_comparison.json \
        --search outputs/direct_visibility_search/search_results.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ACTION_EXPANSION_ORDER = (
    "local",
    "obfuscate",
    "abstract",
    "retain",
)
# This order describes search expansion only.
# It does not imply monotonic privacy exposure.
VALID_ACTIONS = frozenset(ACTION_EXPANSION_ORDER)
TRANSFORMED_ACTIONS = frozenset({"abstract", "obfuscate"})
TRANSITION_TYPES = (
    "to_retain",
    "from_retain",
    "local_to_transformed",
    "transformed_to_local",
    "between_transforms",
    "unknown",
    "multi_action",
)


@dataclass
class CheckReport:
    passes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    hard_invariant_failures: list[str] = field(default_factory=list)
    allowed_non_monotonic_transitions: list[str] = field(default_factory=list)
    suspicious_transitions: list[str] = field(default_factory=list)
    transition_statistics: dict[str, int] = field(
        default_factory=lambda: {name: 0 for name in TRANSITION_TYPES}
    )

    def passed(self, message: str) -> None:
        self.passes.append(message)

    def warned(self, message: str) -> None:
        self.warnings.append(message)

    def failed(self, message: str) -> None:
        self.failures.append(message)

    def hard_failed(self, message: str) -> None:
        self.hard_invariant_failures.append(message)

    @property
    def ok(self) -> bool:
        return not self.failures and not self.hard_invariant_failures


def _as_float(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def _complete_raw_in_request(raw: Any, request: Any) -> bool:
    raw_text = _normalize(raw)
    request_text = _normalize(request)
    return bool(raw_text and request_text and raw_text in request_text)


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number} is not a JSON object")
        rows.append(row)
    return rows


def _policy_results(data: dict[str, Any]) -> list[dict[str, Any]]:
    results = data.get("policy_results", [])
    return [row for row in results if isinstance(row, dict)]


def _unit_rows(
    policy_result: dict[str, Any],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    fast_tie = policy_result.get("fast_tie")
    if not isinstance(fast_tie, dict):
        return []
    units = fast_tie.get("unit_exposures", [])
    allocation = policy_result.get("allocation_policy", {})
    allocated_units = allocation.get("allocated_units", [])
    allocated_by_id = {
        str(unit.get("unit_id", unit.get("id", ""))): unit
        for unit in allocated_units
        if isinstance(unit, dict)
    }
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for unit in units:
        if not isinstance(unit, dict):
            continue
        unit_id = str(unit.get("unit_id", ""))
        rows.append((unit, allocated_by_id.get(unit_id, {})))
    return rows


def check_comparison(
    data: dict[str, Any],
    report: CheckReport,
    *,
    missing_transmission_threshold: float,
    tolerance: float,
) -> None:
    results = _policy_results(data)
    if not results:
        report.failed("No policy_results found in action-comparison JSON.")
        return

    total_units = 0
    boundary_checked = 0
    range_errors: list[str] = []
    visibility_conflicts: list[str] = []
    unknown_actions: list[str] = []
    allocated_not_found: list[str] = []

    all_retain_total = 0
    all_retain_full = 0

    local_no_leak_total = 0
    local_no_leak_zero = 0

    local_leak_total = 0
    local_leak_full = 0

    exact_boundary_total = 0
    exact_boundary_full = 0

    partial_total = 0
    partial_valid = 0
    partial_examples: list[str] = []

    policy_exposures: dict[str, float] = {}

    for policy in results:
        policy_name = str(policy.get("policy_name", "unknown"))
        request = str(policy.get("minimal_cloud_request", ""))
        fast_tie = policy.get("fast_tie")
        if not isinstance(fast_tie, dict):
            report.failed(f"{policy_name}: missing fast_tie payload.")
            continue

        policy_exposures[policy_name] = _as_float(
            fast_tie.get("total_exposure")
        )

        for unit, allocated in _unit_rows(policy):
            total_units += 1
            unit_id = str(unit.get("unit_id", "unknown"))
            action = str(unit.get("action", "")).strip().lower()
            raw = unit.get("raw_content", allocated.get("raw_content"))
            transformed = unit.get(
                "transformed_content",
                allocated.get("transformed_content"),
            )
            direct = _as_float(unit.get("direct_visibility"))
            metadata = unit.get("metadata", {})
            direct_meta = (
                metadata.get("direct_visibility", {})
                if isinstance(metadata, dict)
                else {}
            )
            if not isinstance(direct_meta, dict):
                direct_meta = {}

            label = f"{policy_name}/{unit_id}"

            if bool(direct_meta.get("request_boundary_checked")):
                boundary_checked += 1

            if not (0.0 - tolerance <= direct <= 1.0 + tolerance):
                range_errors.append(f"{label}: direct_visibility={direct}")

            if bool(direct_meta.get("visibility_conflict")):
                visibility_conflicts.append(label)

            reason = str(direct_meta.get("reason", ""))
            if reason == "unknown_action_conservative_fallback":
                unknown_actions.append(label)

            if reason == "allocated_value_not_found_in_cloud_request":
                allocated_not_found.append(label)

            raw_in_request = bool(
                direct_meta.get("raw_value_found_in_cloud_request")
            )
            if not raw_in_request:
                raw_in_request = _complete_raw_in_request(raw, request)

            if policy_name == "all_retain" and action == "retain" and raw:
                all_retain_total += 1
                if abs(direct - 1.0) <= tolerance:
                    all_retain_full += 1

            if action == "local":
                if raw_in_request:
                    local_leak_total += 1
                    if abs(direct - 1.0) <= tolerance:
                        local_leak_full += 1
                else:
                    local_no_leak_total += 1
                    if abs(direct) <= tolerance:
                        local_no_leak_zero += 1

            if raw_in_request:
                exact_boundary_total += 1
                if abs(direct - 1.0) <= tolerance:
                    exact_boundary_full += 1

            partial_method = direct_meta.get("partial_coverage_method")
            partial_coverage = _as_float(
                direct_meta.get("partial_coverage"),
                default=0.0,
            )
            if partial_method:
                partial_total += 1
                is_valid = (
                    -tolerance <= partial_coverage <= 1.0 + tolerance
                    and direct + tolerance >= partial_coverage
                )
                if is_valid:
                    partial_valid += 1
                if len(partial_examples) < 8:
                    partial_examples.append(
                        f"{label}: action={action}, raw={raw!r}, "
                        f"transformed={transformed!r}, coverage={partial_coverage:.4f}, "
                        f"direct={direct:.4f}, method={partial_method}"
                    )

    if total_units == 0:
        report.failed("Fast-TIE contains no unit_exposures.")
        return

    if boundary_checked == total_units:
        report.passed(
            f"Request boundary checked for all units ({boundary_checked}/{total_units})."
        )
    else:
        report.failed(
            f"Request boundary checked for only {boundary_checked}/{total_units} units."
        )

    if not range_errors:
        report.passed("All direct_visibility values are in [0, 1].")
    else:
        report.failed(
            "Out-of-range direct_visibility values: " + "; ".join(range_errors[:10])
        )

    if all_retain_total == 0:
        report.failed("No RETAIN units found in the all_retain policy.")
    elif all_retain_full == all_retain_total:
        report.passed(
            f"all_retain gives direct_visibility=1 for all RETAIN units "
            f"({all_retain_full}/{all_retain_total})."
        )
    else:
        report.failed(
            f"all_retain gives direct_visibility=1 for only "
            f"{all_retain_full}/{all_retain_total} RETAIN units."
        )

    if local_no_leak_total == 0:
        report.warned("No LOCAL-without-leak cases were present.")
    elif local_no_leak_zero == local_no_leak_total:
        report.passed(
            f"All LOCAL units without request leakage score 0 "
            f"({local_no_leak_zero}/{local_no_leak_total})."
        )
    else:
        report.failed(
            f"Only {local_no_leak_zero}/{local_no_leak_total} LOCAL units "
            "without request leakage score 0."
        )

    if local_leak_total == 0:
        report.warned(
            "No natural LOCAL boundary-leak case was present. "
            "Keep the dedicated unit test for this condition."
        )
    elif local_leak_full == local_leak_total:
        report.passed(
            f"All leaking LOCAL units score 1 ({local_leak_full}/{local_leak_total})."
        )
    else:
        report.failed(
            f"Only {local_leak_full}/{local_leak_total} leaking LOCAL units score 1."
        )

    if exact_boundary_total == 0:
        report.warned("No raw values were found in any cloud request.")
    elif exact_boundary_full == exact_boundary_total:
        report.passed(
            f"Every raw value found in the cloud request scores 1 "
            f"({exact_boundary_full}/{exact_boundary_total})."
        )
    else:
        report.failed(
            f"Only {exact_boundary_full}/{exact_boundary_total} raw values found "
            "in cloud requests score 1."
        )

    if partial_total == 0:
        report.warned(
            "No partial-coverage cases occurred in this comparison sample. "
            "Use a masked ID or numeric-value sample to exercise this branch."
        )
    elif partial_valid == partial_total:
        report.passed(
            f"All partial-coverage records are valid ({partial_valid}/{partial_total})."
        )
        for example in partial_examples:
            report.warned("Partial coverage example: " + example)
    else:
        report.failed(
            f"Only {partial_valid}/{partial_total} partial-coverage records are valid."
        )

    missing_rate = len(allocated_not_found) / total_units
    if missing_rate <= missing_transmission_threshold:
        report.passed(
            f"allocated_value_not_found_in_cloud_request rate is "
            f"{missing_rate:.2%} ({len(allocated_not_found)}/{total_units}), "
            f"within threshold {missing_transmission_threshold:.2%}."
        )
    else:
        report.failed(
            f"allocated_value_not_found_in_cloud_request rate is "
            f"{missing_rate:.2%} ({len(allocated_not_found)}/{total_units}), "
            f"above threshold {missing_transmission_threshold:.2%}. "
            f"Examples: {', '.join(allocated_not_found[:10])}"
        )

    if visibility_conflicts:
        report.failed(
            f"Found {len(visibility_conflicts)} action/visibility conflicts: "
            + ", ".join(visibility_conflicts[:10])
        )
    else:
        report.passed("No action/visible_to_cloud conflicts were found.")

    if unknown_actions:
        report.failed(
            f"Found {len(unknown_actions)} unknown actions: "
            + ", ".join(unknown_actions[:10])
        )
    else:
        report.passed("No unknown-action fallback was used.")

    all_retain_exposure = policy_exposures.get("all_retain")
    other_exposures = {
        name: value
        for name, value in policy_exposures.items()
        if name != "all_retain" and not math.isnan(value)
    }
    if all_retain_exposure is None or math.isnan(all_retain_exposure):
        report.failed("all_retain has no valid Fast-TIE total_exposure.")
    elif not other_exposures:
        report.warned("No other policies are available for ordering comparison.")
    else:
        violating = {
            name: value
            for name, value in other_exposures.items()
            if value >= all_retain_exposure - tolerance
        }
        if not violating:
            report.passed(
                f"all_retain has the highest Fast-TIE exposure "
                f"({all_retain_exposure:.4f})."
            )
        else:
            details = ", ".join(
                f"{name}={value:.4f}" for name, value in violating.items()
            )
            report.failed(
                f"all_retain={all_retain_exposure:.4f} is not strictly above: {details}"
            )


def _canonical_action(value: Any) -> str:
    normalized = str(getattr(value, "value", value) or "").strip().lower()
    for prefix in ("informationaction.", "action."):
        if normalized.startswith(prefix):
            return normalized[len(prefix):]
    return normalized


def _single_action_change(
    left: dict[str, str],
    right: dict[str, str],
) -> tuple[str, str, str] | None:
    """Return the sole changed unit without assigning privacy rank to actions."""

    if set(left) != set(right):
        return None
    changes = [
        (
            str(unit_id),
            _canonical_action(left[unit_id]),
            _canonical_action(right[unit_id]),
        )
        for unit_id in sorted(left, key=str)
        if _canonical_action(left[unit_id]) != _canonical_action(right[unit_id])
    ]
    return changes[0] if len(changes) == 1 else None


def classify_action_transition(old_action: str, new_action: str) -> str:
    old = _canonical_action(old_action)
    new = _canonical_action(new_action)
    if old == new:
        return "same"
    if old not in VALID_ACTIONS or new not in VALID_ACTIONS:
        return "unknown"
    if new == "retain":
        return "to_retain"
    if old == "retain":
        return "from_retain"
    if old == "local" and new in TRANSFORMED_ACTIONS:
        return "local_to_transformed"
    if old in TRANSFORMED_ACTIONS and new == "local":
        return "transformed_to_local"
    if old in TRANSFORMED_ACTIONS and new in TRANSFORMED_ACTIONS:
        return "between_transforms"
    return "unknown"


def _state_key(state: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted(
            ((str(unit_id), _canonical_action(action)) for unit_id, action in state.items()),
            key=lambda item: item[0],
        )
    )


def _changed_action_count(left: dict[str, Any], right: dict[str, Any]) -> int | None:
    if set(left) != set(right):
        return None
    return sum(
        _canonical_action(left[unit_id]) != _canonical_action(right[unit_id])
        for unit_id in left
    )


def _direct_visibility_for_unit(trace_item: dict[str, Any], unit_id: str) -> float | None:
    direct_map = trace_item.get("direct_visibility_by_unit")
    if isinstance(direct_map, dict) and unit_id in direct_map:
        value = _as_float(direct_map[unit_id])
        return None if math.isnan(value) else value

    fast_tie = trace_item.get("fast_tie")
    if not isinstance(fast_tie, dict):
        return None
    unit_exposures = fast_tie.get("unit_exposures", [])
    if not isinstance(unit_exposures, list):
        return None
    for unit in unit_exposures:
        if isinstance(unit, dict) and str(unit.get("unit_id")) == unit_id:
            value = _as_float(unit.get("direct_visibility"))
            return None if math.isnan(value) else value
    return None


def _trace_transitions(
    trace: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return parent transitions, with consecutive legacy entries as fallback."""

    by_state = {
        _state_key(item["state"]): item
        for item in trace
        if isinstance(item, dict) and isinstance(item.get("state"), dict)
    }
    transitions: list[tuple[dict[str, Any], dict[str, Any]]] = []
    previous: dict[str, Any] | None = None
    for item in trace:
        if not isinstance(item, dict) or not isinstance(item.get("state"), dict):
            continue
        parent_state = item.get("parent_state")
        if isinstance(parent_state, dict):
            parent = by_state.get(_state_key(parent_state))
            if parent is None:
                parent = {
                    "state": parent_state,
                    "exposure": item.get("parent_exposure"),
                }
            transitions.append((parent, item))
        elif previous is not None:
            transitions.append((previous, item))
        previous = item
    return transitions


def check_search(
    rows: list[dict[str, Any]],
    report: CheckReport,
    *,
    tolerance: float,
    strict_search_monotonicity: bool = False,
) -> None:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if not ok_rows:
        report.failed("No successful search rows found.")
        return

    missing_fast_tie: list[str] = []
    missing_trace: list[str] = []
    downward_pops: list[str] = []
    retain_failures = 0
    unknown_failures = 0
    retain_transitions_without_unit_evidence = 0
    passed_constraints = 0

    for row in ok_rows:
        sample_id = str(row.get("sample_id", "unknown"))
        fast_tie = row.get("fast_tie")
        if not isinstance(fast_tie, dict):
            missing_fast_tie.append(sample_id)

        search = row.get("search", {})
        trace = search.get("search_trace", []) if isinstance(search, dict) else []
        if not isinstance(trace, list) or not trace:
            missing_trace.append(sample_id)
            continue

        if bool(search.get("utility_constraint_satisfied")):
            passed_constraints += 1

        exposures = [_as_float(item.get("exposure")) for item in trace]
        for index in range(1, len(exposures)):
            if exposures[index] + tolerance < exposures[index - 1]:
                downward_pops.append(
                    f"{sample_id}: trace[{index - 1}]={exposures[index - 1]:.4f} "
                    f"-> trace[{index}]={exposures[index]:.4f}"
                )

        for old_item, new_item in _trace_transitions(trace):
            old_state = old_item.get("state", {})
            new_state = new_item.get("state", {})
            if not isinstance(old_state, dict) or not isinstance(new_state, dict):
                continue
            change = _single_action_change(old_state, new_state)
            if change is None:
                changed_count = _changed_action_count(old_state, new_state)
                if changed_count is None or changed_count > 1:
                    report.transition_statistics["multi_action"] += 1
                continue

            unit_id, old_action, new_action = change
            transition_type = classify_action_transition(old_action, new_action)
            if transition_type == "same":
                continue
            report.transition_statistics[transition_type] += 1

            old_exposure = _as_float(old_item.get("exposure"))
            new_exposure = _as_float(new_item.get("exposure"))
            delta = new_exposure - old_exposure
            details = (
                f"{sample_id}/{unit_id} {old_action}->{new_action}, "
                f"exposure {old_exposure:.4f}->{new_exposure:.4f}, delta={delta:+.4f}"
            )

            if transition_type == "unknown":
                unknown_failures += 1
                report.hard_failed("Unknown action transition: " + details)
                continue

            if transition_type == "to_retain":
                direct_visibility = _direct_visibility_for_unit(new_item, unit_id)
                if direct_visibility is None:
                    retain_transitions_without_unit_evidence += 1
                elif direct_visibility < 1.0 - tolerance:
                    retain_failures += 1
                    report.hard_failed(
                        f"Retain transition direct_visibility={direct_visibility:.4f}, expected 1: "
                        + details
                    )
                if new_exposure + tolerance < old_exposure:
                    retain_failures += 1
                    report.hard_failed(
                        "retain transition reduced total exposure: "
                        + details
                        + f"; old_state={old_state}; new_state={new_state}"
                    )
                continue

            if transition_type == "between_transforms":
                if new_exposure + tolerance < old_exposure:
                    message = "Allowed between-transform non-monotonic transition: " + details
                    report.allowed_non_monotonic_transitions.append(message)
                continue

            suspicious_message: str | None = None
            if (
                transition_type == "local_to_transformed"
                and new_exposure + tolerance < old_exposure
            ):
                suspicious_message = "Local-to-transformed exposure decrease: " + details
            elif (
                transition_type == "transformed_to_local"
                and new_exposure > old_exposure + tolerance
            ):
                suspicious_message = (
                    "Transformed-to-local exposure increase (check request residual leakage, "
                    "indirect inference, metadata effects, or duplicated raw values): "
                    + details
                )
            if suspicious_message is not None:
                report.suspicious_transitions.append(suspicious_message)

    if missing_fast_tie:
        report.failed(
            "Search rows missing Fast-TIE: " + ", ".join(missing_fast_tie[:10])
        )
    else:
        report.passed(f"All {len(ok_rows)} successful search rows contain Fast-TIE.")

    if missing_trace:
        report.failed(
            "Search rows missing search_trace: " + ", ".join(missing_trace[:10])
        )
    else:
        report.passed(f"All {len(ok_rows)} successful search rows contain search traces.")

    if not retain_failures:
        report.passed(
            "No retain-transition hard invariant violations."
        )

    if not unknown_failures:
        report.passed("No unknown action transitions.")

    if retain_transitions_without_unit_evidence:
        report.warned(
            f"{retain_transitions_without_unit_evidence} retain transition(s) lacked "
            "unit-level direct-visibility evidence; only total exposure was checked."
        )

    report.warned(
        "Allowed between-transform non-monotonic transitions: "
        f"{len(report.allowed_non_monotonic_transitions)}."
    )
    report.warned(
        "Suspicious local/transformed transitions: "
        f"{len(report.suspicious_transitions)}."
    )
    if strict_search_monotonicity and report.suspicious_transitions:
        report.failed(
            "Strict search monotonicity rejected suspicious transitions: "
            + "; ".join(report.suspicious_transitions[:8])
        )

    if downward_pops:
        report.warned(
            f"Priority-queue trace had {len(downward_pops)} downward exposure transitions. "
            "This is not automatically incorrect, but it indicates non-monotonic candidate "
            "generation or exposure ordering. Examples: "
            + "; ".join(downward_pops[:8])
        )
    else:
        report.passed("Search traces are nondecreasing in popped-state exposure.")

    report.warned(
        f"Utility constraint satisfied for {passed_constraints}/{len(ok_rows)} successful samples."
    )


def _render(report: CheckReport) -> str:
    warning_count = (
        len(report.warnings)
        + len(report.allowed_non_monotonic_transitions)
        + len(report.suspicious_transitions)
    )
    failure_count = len(report.failures) + len(report.hard_invariant_failures)
    lines = [
        "Fast-TIE Direct Visibility Acceptance Report",
        "=" * 48,
        "",
        f"PASS: {len(report.passes)}",
        f"WARN: {warning_count}",
        f"FAIL: {failure_count}",
        "",
    ]
    for label, items in (
        ("PASS", report.passes),
        ("WARN", report.warnings),
        ("FAIL", report.failures),
        ("HARD INVARIANT FAILURES", report.hard_invariant_failures),
        ("ALLOWED NON-MONOTONIC TRANSITIONS", report.allowed_non_monotonic_transitions),
        ("SUSPICIOUS TRANSITIONS", report.suspicious_transitions),
    ):
        if not items:
            continue
        lines.append(label)
        lines.append("-" * len(label))
        for item in items:
            lines.append(f"- {item}")
        lines.append("")
    if any(report.transition_statistics.values()):
        lines.append("TRANSITION STATISTICS")
        lines.append("-" * len("TRANSITION STATISTICS"))
        for name in TRANSITION_TYPES:
            lines.append(f"- {name}: {report.transition_statistics[name]}")
        lines.append("")
    lines.append("FINAL: " + ("PASS" if report.ok else "FAIL"))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparison",
        type=Path,
        help="Action-comparison JSON output.",
    )
    parser.add_argument(
        "--search",
        type=Path,
        help="Operationalize search_results.jsonl output.",
    )
    parser.add_argument(
        "--missing-transmission-threshold",
        type=float,
        default=0.10,
        help="Maximum accepted allocated_value_not_found rate (default: 0.10).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-8,
    )
    parser.add_argument(
        "--strict-search-monotonicity",
        action="store_true",
        help=(
            "Upgrade suspicious local/transformed transitions to failures; "
            "between-transform decreases remain warnings."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Optional path for the text report.",
    )
    args = parser.parse_args()

    if args.comparison is None and args.search is None:
        parser.error("Provide --comparison and/or --search.")

    if not 0.0 <= args.missing_transmission_threshold <= 1.0:
        parser.error("--missing-transmission-threshold must be in [0, 1].")

    report = CheckReport()

    if args.comparison is not None:
        check_comparison(
            _load_json(args.comparison),
            report,
            missing_transmission_threshold=args.missing_transmission_threshold,
            tolerance=args.tolerance,
        )

    if args.search is not None:
        check_search(
            _load_jsonl(args.search),
            report,
            tolerance=args.tolerance,
            strict_search_monotonicity=args.strict_search_monotonicity,
        )

    rendered = _render(report)
    print(rendered)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")

    raise SystemExit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
