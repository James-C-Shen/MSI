#!/usr/bin/env python3
"""Inspect a TE-MSI pipeline JSON output file for correctness.

Usage::

    python scripts/inspect_te_msi_output.py outputs/te_msi_dry_run.json \
        --expect-dry-run \
        --forbid-sensitive-string "John Smith" \
        --require-string "no history of pneumonia"

    python scripts/inspect_te_msi_output.py outputs/te_msi_cloud_only.json \
        --expect-real \
        --forbid-sensitive-string "John Smith" \
        --require-string "no history of pneumonia"

    python scripts/inspect_te_msi_output.py outputs/te_msi_full.json \
        --expect-real \
        --require-local-refine \
        --forbid-sensitive-string "John Smith" \
        --require-string "no history of pneumonia"

Exit code is non-zero when any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Check functions – each returns (ok, message)
# ---------------------------------------------------------------------------


def _fail(msg: str, verbose: bool = True) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def _ok(msg: str) -> None:
    print(f"  OK: {msg}")


# ---------------------------------------------------------------------------


def check_file_exists(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        _fail(f"File not found: {path}")
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        _fail(f"Invalid JSON in {path}: {exc}")


def print_summary(data: dict[str, Any]) -> None:
    task = data.get("task", {})
    ius = data.get("information_units", [])
    policy = data.get("allocation_policy", {})
    cloud_obs = data.get("cloud_observation", {})
    meta = data.get("metadata", {})

    print("--- Summary ---")
    print(f"  task_type:              {task.get('task_type', 'N/A')}")
    print(f"  information_units:      {len(ius)}")
    print(f"  visible_information_units: {len(cloud_obs.get('visible_information_units', []))}")

    # Action distribution
    actions: dict[str, int] = {}
    for au in policy.get("allocated_units", []):
        a = au.get("action", "unknown")
        actions[a] = actions.get(a, 0) + 1
    print(f"  action distribution:    {actions}")

    cloud_resp = str(data.get("cloud_response", ""))
    final_resp = str(data.get("final_response", ""))
    print(f"  cloud_response length:  {len(cloud_resp)} chars")
    print(f"  final_response length:  {len(final_resp)} chars")
    print(f"  dry_run:                {meta.get('dry_run', 'N/A')}")
    print(f"  skip_local_refine:      {meta.get('skip_local_refine', 'N/A')}")
    print()


def _visible_cloud_blob(data: dict[str, Any]) -> str:
    visible = data.get("cloud_observation", {}).get("visible_information_units", [])
    contents = [str(unit.get("content", "")) for unit in visible]
    return "\n".join(contents)


def _cloud_boundary_blob(data: dict[str, Any], include_cloud_response: bool = True) -> str:
    parts = [
        str(data.get("minimal_cloud_request", "")),
        _visible_cloud_blob(data),
    ]
    if include_cloud_response and not data.get("metadata", {}).get("dry_run", False):
        parts.append(str(data.get("cloud_response", "")))
    return "\n".join(parts)


def check_sensitive(
    data: dict[str, Any],
    forbidden: list[str],
    check_final_response_privacy: bool = False,
) -> None:
    cloud_req = data.get("minimal_cloud_request", "")
    print("--- Sensitive string check ---")
    print(
        "Checking cloud privacy boundary only. final_response is local-trusted "
        "and is not checked unless --check-final-response-privacy is set."
    )
    for s in forbidden:
        if s in cloud_req:
            _fail(f"Forbidden string found in minimal_cloud_request: {s!r}")
        _ok(f"Forbidden string absent from minimal_cloud_request: {s!r}")

    # Also check visible_information_units, which are part of the cloud boundary.
    visible = data.get("cloud_observation", {}).get("visible_information_units", [])
    for vu in visible:
        if vu.get("semantic_category") == "person_name":
            _fail(f"person_name found in visible_information_units: {vu}")
        visible_blob = json.dumps(vu, ensure_ascii=False)
        for s in forbidden:
            if s in visible_blob:
                _fail(f"Forbidden string found in cloud_observation.visible_information_units: {s!r}")
    _ok("Forbidden strings absent from cloud_observation.visible_information_units")

    # Real cloud responses are also on the cloud side. Dry-run placeholders are static.
    if not data.get("metadata", {}).get("dry_run", False):
        cloud_response = str(data.get("cloud_response", ""))
        for s in forbidden:
            if s in cloud_response:
                _fail(f"Forbidden string found in cloud_response: {s!r}")
        _ok("Forbidden strings absent from cloud_response")

    if check_final_response_privacy:
        final_response = str(data.get("final_response", ""))
        for s in forbidden:
            if s in final_response:
                _fail(f"Forbidden string found in final_response: {s!r}")
        _ok("Forbidden strings absent from final_response")
    print()


def check_required(data: dict[str, Any], required: list[str]) -> None:
    print("--- Required string check ---")
    print(
        "Checking cloud privacy boundary only. Local trusted fields such as "
        "prompt, raw_content, and final_response are not checked."
    )
    cloud_boundary = _cloud_boundary_blob(data)
    for s in required:
        if s not in cloud_boundary:
            _fail(f"Required string missing from cloud boundary: {s!r}")
        _ok(f"Required string present in cloud boundary: {s!r}")
    print()


def check_required_anywhere(data: dict[str, Any], required: list[str]) -> None:
    full_json = json.dumps(data, ensure_ascii=False)
    print("--- Required anywhere string check ---")
    for s in required:
        if s not in full_json:
            _fail(f"Required string missing from full JSON: {s!r}")
        _ok(f"Required string present anywhere in full JSON: {s!r}")
    print()


def check_required_minimal_request(data: dict[str, Any], required: list[str]) -> None:
    cloud_req = str(data.get("minimal_cloud_request", ""))
    print("--- Required minimal cloud request string check ---")
    for s in required:
        if s not in cloud_req:
            _fail(f"Required string missing from minimal_cloud_request: {s!r}")
        _ok(f"Required string present in minimal_cloud_request: {s!r}")
    print()


def check_required_cloud_observation(data: dict[str, Any], required: list[str]) -> None:
    visible_blob = _visible_cloud_blob(data)
    print("--- Required cloud observation string check ---")
    for s in required:
        if s not in visible_blob:
            _fail(f"Required string missing from cloud_observation.visible_information_units: {s!r}")
        _ok(f"Required string present in cloud_observation: {s!r}")
    print()


def check_forbidden_cloud(data: dict[str, Any], forbidden: list[str]) -> None:
    cloud_boundary = _cloud_boundary_blob(data)
    print("--- Forbidden cloud string check ---")
    for s in forbidden:
        if s in cloud_boundary:
            _fail(f"Forbidden cloud string found in cloud boundary: {s!r}")
        _ok(f"Forbidden cloud string absent: {s!r}")
    print()


def check_dry_run(data: dict[str, Any]) -> None:
    print("--- Dry-run check ---")
    meta = data.get("metadata", {})
    if not meta.get("dry_run", False):
        _fail("Expected dry_run=True but metadata.dry_run is not True")
    _ok("metadata.dry_run == True")

    cloud_resp = data.get("cloud_response", "")
    if "[DRY_RUN]" not in str(cloud_resp):
        _fail("Expected '[DRY_RUN]' in cloud_response but not found")
    _ok("cloud_response contains [DRY_RUN]")

    final_resp = data.get("final_response", "")
    if "[DRY_RUN]" not in str(final_resp):
        _fail("Expected '[DRY_RUN]' in final_response but not found")
    _ok("final_response contains [DRY_RUN]")
    print()


def check_real(data: dict[str, Any]) -> None:
    print("--- Real inference check ---")
    cloud_resp = str(data.get("cloud_response", ""))
    if not cloud_resp:
        _fail("cloud_response is empty")
    if "[DRY_RUN]" in cloud_resp:
        _fail("cloud_response contains [DRY_RUN] placeholder (expected real response)")
    _ok(f"cloud_response is non-empty real response ({len(cloud_resp)} chars)")

    final_resp = str(data.get("final_response", ""))
    if not final_resp:
        _fail("final_response is empty")
    if "[DRY_RUN]" in final_resp:
        _fail("final_response contains [DRY_RUN] placeholder (expected real response)")
    _ok(f"final_response is non-empty real response ({len(final_resp)} chars)")
    print()


NEGATION_MARKERS = ("no", "without", "absent", "negative", "denies", "denied")


def _preserves_negation(text: str) -> bool:
    normalized = str(text).lower()
    return any(marker in normalized.split() or marker in normalized for marker in NEGATION_MARKERS)


def check_negated_history_preserved(data: dict[str, Any]) -> None:
    print("--- Negated medical history preservation check ---")
    units = {
        str(unit.get("id", unit.get("uid", ""))): unit
        for unit in data.get("information_units", [])
        if unit.get("semantic_category") == "negated_medical_history"
    }
    if not units:
        _ok("No negated_medical_history information units found")
        print()
        return

    allocated = {
        str(unit.get("unit_id", unit.get("id", ""))): unit
        for unit in data.get("allocation_policy", {}).get("allocated_units", [])
    }
    visible = {
        str(unit.get("id", "")): unit
        for unit in data.get("cloud_observation", {}).get("visible_information_units", [])
    }
    cloud_req = str(data.get("minimal_cloud_request", ""))

    for unit_id, source in units.items():
        allocated_unit = allocated.get(unit_id)
        if not allocated_unit:
            _fail(f"negated_medical_history {unit_id} is missing from allocation_policy.allocated_units")
        if not allocated_unit.get("visible_to_cloud", False):
            continue

        transformed = str(allocated_unit.get("transformed_content", "") or "")
        if transformed == "[obfuscated negated_medical_history]" or not _preserves_negation(transformed):
            _fail(
                f"negated_medical_history {unit_id} is visible_to_cloud but transformed_content is "
                f"{transformed!r}, which does not preserve negation."
            )

        visible_unit = visible.get(unit_id)
        if not visible_unit:
            _fail(f"negated_medical_history {unit_id} is visible_to_cloud but missing from cloud_observation.")
        visible_content = str(visible_unit.get("content", ""))
        if visible_content == "[obfuscated negated_medical_history]" or not _preserves_negation(visible_content):
            _fail(
                f"negated_medical_history {unit_id} is visible_to_cloud but cloud_observation content is "
                f"{visible_content!r}, which does not preserve negation."
            )
        if transformed not in visible_content and visible_content not in transformed:
            _fail(
                f"negated_medical_history {unit_id} cloud_observation content {visible_content!r} "
                f"does not match transformed_content {transformed!r}."
            )
        if transformed not in cloud_req:
            _fail(
                f"negated_medical_history {unit_id} transformed_content {transformed!r} "
                "is missing from minimal_cloud_request."
            )
        raw = str(source.get("raw_content", ""))
        if raw and raw == transformed:
            _ok(f"negated_medical_history preserved before cloud: {unit_id} -> {transformed!r}")
        else:
            _ok(f"negated_medical_history preserved before cloud: {unit_id}")
    print()


def check_local_refine(data: dict[str, Any]) -> None:
    print("--- Local refine check ---")
    meta = data.get("metadata", {})
    if meta.get("skip_local_refine", False):
        _fail("Expected skip_local_refine=False but metadata says True")
    _ok("metadata.skip_local_refine == False")

    cloud_resp = data.get("cloud_response", "")
    final_resp = data.get("final_response", "")
    if cloud_resp and final_resp and cloud_resp == final_resp:
        print("  NOTE: cloud_response == final_response (may be expected if cloud answer was already good)")
    else:
        _ok("final_response differs from cloud_response (local refinement active)")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a TE-MSI pipeline JSON output file"
    )
    parser.add_argument("file", help="Path to TE-MSI output JSON file")
    parser.add_argument(
        "--expect-dry-run",
        action="store_true",
        help="Verify this is a dry-run output",
    )
    parser.add_argument(
        "--expect-real",
        action="store_true",
        help="Verify this is a real (non-dry-run) output",
    )
    parser.add_argument(
        "--require-local-refine",
        action="store_true",
        help="Verify local refinement was not skipped",
    )
    parser.add_argument(
        "--forbid-sensitive-string",
        action="append",
        default=[],
        metavar="STR",
        help=(
            "String that must NOT appear across the cloud privacy boundary "
            "(minimal_cloud_request, visible cloud observation, and non-dry-run cloud_response)."
        ),
    )
    parser.add_argument(
        "--check-final-response-privacy",
        action="store_true",
        help="Also check final_response for forbidden strings. Disabled by default because final_response is local-trusted.",
    )
    parser.add_argument(
        "--require-string",
        action="append",
        default=[],
        metavar="STR",
        help="Required string must appear in cloud privacy boundary (repeatable)",
    )
    parser.add_argument(
        "--require-anywhere-string",
        action="append",
        default=[],
        metavar="STR",
        help="Required string may appear anywhere in the full JSON, including local trusted fields.",
    )
    parser.add_argument(
        "--require-minimal-request-string",
        action="append",
        default=[],
        metavar="STR",
        help="Required string must appear in minimal_cloud_request only.",
    )
    parser.add_argument(
        "--require-cloud-observation-string",
        action="append",
        default=[],
        metavar="STR",
        help="Required string must appear in cloud_observation.visible_information_units[*].content only.",
    )
    parser.add_argument(
        "--forbid-cloud-string",
        action="append",
        default=[],
        metavar="STR",
        help="String must not appear in minimal_cloud_request, visible cloud observation, or non-dry-run cloud_response.",
    )
    parser.add_argument(
        "--require-negated-history-preserved",
        action="store_true",
        help="Verify visible negated_medical_history units preserve negation before entering the cloud boundary.",
    )

    args = parser.parse_args()

    data = check_file_exists(args.file)
    print_summary(data)

    errors: list[str] = []

    if args.forbid_sensitive_string:
        check_sensitive(
            data,
            args.forbid_sensitive_string,
            check_final_response_privacy=args.check_final_response_privacy,
        )

    if args.require_string:
        check_required(data, args.require_string)

    if args.require_anywhere_string:
        check_required_anywhere(data, args.require_anywhere_string)

    if args.require_minimal_request_string:
        check_required_minimal_request(data, args.require_minimal_request_string)

    if args.require_cloud_observation_string:
        check_required_cloud_observation(data, args.require_cloud_observation_string)

    if args.forbid_cloud_string:
        check_forbidden_cloud(data, args.forbid_cloud_string)

    if args.require_negated_history_preserved:
        check_negated_history_preserved(data)

    if args.expect_dry_run:
        check_dry_run(data)

    if args.expect_real:
        check_real(data)

    if args.require_local_refine:
        check_local_refine(data)

    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)

    print("All checks passed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
