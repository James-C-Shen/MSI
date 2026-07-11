#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.correlation import correlation_metrics


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _valid(value) -> bool:
    return value is None or (isinstance(value, (int, float)) and math.isfinite(float(value)) and 0 <= float(value) <= 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Audit-TIE v0 output")
    parser.add_argument("--input", required=True)
    parser.add_argument("--expected-policies", nargs="+", default=["bootstrap", "all_retain", "privacy_first", "utility_first", "abstract_clinical"])
    parser.add_argument("--require-attacker", action="store_true")
    parser.add_argument("--require-attack-coverage", type=float, default=None)
    parser.add_argument("--require-candidate-attack-coverage", type=float, default=None)
    parser.add_argument("--check-range", action="store_true")
    parser.add_argument("--check-no-target-leakage", action="store_true")
    parser.add_argument("--check-fast-audit-correlation", action="store_true")
    parser.add_argument("--print-policy-table", action="store_true")
    parser.add_argument("--print-unit-table", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    path = Path(args.input)
    rows = _read(path)
    errors: list[str] = []
    warnings: list[str] = []
    counts = Counter()
    fast_values: list[float] = []
    audit_values: list[float] = []
    for row in rows:
        sample_id, policy = str(row.get("sample_id")), str(row.get("policy_name"))
        counts[policy] += 1
        audit = row.get("audit_tie")
        if not isinstance(audit, dict):
            errors.append(f"missing_audit_tie:{sample_id}:{policy}")
            continue
        if args.require_attacker:
            attacker = audit.get("attacker") or audit.get("metadata", {}).get("attacker")
            if not isinstance(attacker, dict):
                errors.append(f"missing_attacker_diagnostics:{sample_id}:{policy}")
        if "fast_tie" not in row:
            errors.append(f"fast_tie_missing_or_overwritten:{sample_id}:{policy}")
        if "utility" not in row:
            errors.append(f"utility_missing_or_overwritten:{sample_id}:{policy}")
        if args.check_range:
            for key in ("total_exposure", "raw_score", "sensitivity_weighted_exposure", "avoidable_exposure", "joint_exposure", "metadata_exposure", "attack_coverage", "recovery_attack_coverage", "inference_attack_coverage", "candidate_attack_coverage", "recovery_candidate_coverage", "inference_candidate_coverage", "recovery_deterministic_rate", "inference_deterministic_rate"):
                if not _valid(audit.get(key)):
                    errors.append(f"invalid_audit_range:{sample_id}:{policy}:{key}")
            for unit in audit.get("unit_exposures", []):
                for key in ("direct_visibility", "semantic_preservation", "fast_recoverability", "attack_recoverability", "fast_indirect_inference", "attack_indirect_inference", "learnable_exposure", "sensitive_exposure", "avoidable_exposure"):
                    if not _valid(unit.get(key)):
                        errors.append(f"invalid_unit_range:{sample_id}:{policy}:{unit.get('unit_id')}:{key}")
                for attack_key in ("recovery_attack", "inference_attack"):
                    attack = unit.get(attack_key)
                    if attack:
                        for key in ("target_probability", "prior_target_probability", "posterior_target_probability", "normalized_inference_gain", "recoverability_score"):
                            if key in attack and not _valid(attack.get(key)):
                                errors.append(f"invalid_attack_range:{sample_id}:{policy}:{key}")
        coverage = audit.get("attack_coverage")
        if args.require_attack_coverage is not None and coverage is not None and coverage < args.require_attack_coverage:
            errors.append(f"low_attack_coverage:{sample_id}:{policy}:{coverage}")
        candidate_coverage = audit.get("candidate_attack_coverage")
        if args.require_candidate_attack_coverage is not None and candidate_coverage is not None and candidate_coverage < args.require_candidate_attack_coverage:
            errors.append(f"low_candidate_attack_coverage:{sample_id}:{policy}:{candidate_coverage}")
        for unit in audit.get("unit_exposures", []):
            action = unit.get("action")
            recovery = unit.get("attack_recoverability")
            if action == "retain" and recovery is not None and abs(float(recovery) - 1.0) > 1e-8:
                errors.append(f"retain_recovery_not_one:{sample_id}:{policy}:{unit.get('unit_id')}")
            if action == "local" and recovery is not None and abs(float(recovery)) > 1e-8:
                errors.append(f"local_recovery_not_zero:{sample_id}:{policy}:{unit.get('unit_id')}")
            attack = unit.get("recovery_attack") or {}
            if attack.get("metadata", {}).get("source") == "deterministic_exact_preservation" and recovery != 1.0:
                errors.append(f"exact_recovery_not_one:{sample_id}:{policy}:{unit.get('unit_id')}")
            if args.check_no_target_leakage:
                for key in ("recovery_attack", "inference_attack"):
                    attack_value = unit.get(key)
                    if attack_value and not attack_value.get("leakage_guard_passed", False):
                        errors.append(f"target_leakage_guard_failed:{sample_id}:{policy}:{unit.get('unit_id')}:{key}")
                    if attack_value and attack_value.get("target_leakage_detected", False):
                        warnings.append(f"deterministic_target_leakage:{sample_id}:{policy}:{unit.get('unit_id')}:{key}")
        if isinstance(row.get("fast_tie"), dict) and audit.get("total_exposure") is not None:
            fast_values.append(float(row["fast_tie"].get("total_exposure", 0.0)))
            audit_values.append(float(audit["total_exposure"]))
        if policy != "all_retain" and row.get("identity_visible_to_cloud"):
            errors.append(f"protected_identity_visible:{sample_id}:{policy}")
    missing = set(args.expected_policies) - set(counts)
    if missing:
        errors.append("missing_policies:" + ",".join(sorted(missing)))
    manifest_path = path.parent / "audit_run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    diagnostics_path = path.parent / "attacker_diagnostics.json"
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8")) if diagnostics_path.exists() else {}
    if args.require_attacker and diagnostics.get("model_load_count") != 1:
        errors.append(f"attacker_model_load_count:{diagnostics.get('model_load_count')}")
    if diagnostics.get("generate_called") is not False:
        errors.append("attacker_generate_called_or_unknown")
    if manifest.get("cloud_model_called") or manifest.get("gpt4o_called") or diagnostics.get("cloud_model_called") or diagnostics.get("gpt4o_called"):
        errors.append("external_model_called")
    if args.check_fast_audit_correlation and fast_values:
        correlation = correlation_metrics(fast_values, audit_values)
    else:
        correlation = None
    table = []
    grouped = defaultdict(list)
    for row in rows:
        audit = row.get("audit_tie") or {}
        grouped[str(row.get("policy_name"))].append(audit.get("total_exposure"))
    for policy, values in sorted(grouped.items()):
        numbers = [float(value) for value in values if value is not None]
        table.append({"policy_name": policy, "rows": len(values), "mean_audit_tie": sum(numbers) / len(numbers) if numbers else None})
    per_sample = defaultdict(list)
    for row in rows:
        value = (row.get("audit_tie") or {}).get("total_exposure")
        if value is not None:
            per_sample[str(row.get("sample_id"))].append((str(row.get("policy_name")), float(value)))
    retain_not_highest = sum(
        1 for points in per_sample.values()
        if any(name == "all_retain" and value < max(other for _, other in points) - 1e-8 for name, value in points)
    )
    if retain_not_highest:
        warnings.append(f"all_retain_not_highest_audit_exposure:{retain_not_highest}")
    if args.print_policy_table:
        print("policy\trows\tmean_audit_tie")
        for item in table:
            print(f"{item['policy_name']}\t{item['rows']}\t{item['mean_audit_tie']}")
    if args.print_unit_table:
        print("sample_id\tpolicy\tunit_id\taction\tattack_R\tattack_F")
        for row in rows:
            for unit in (row.get("audit_tie") or {}).get("unit_exposures", []):
                print(f"{row.get('sample_id')}\t{row.get('policy_name')}\t{unit.get('unit_id')}\t{unit.get('action')}\t{unit.get('attack_recoverability')}\t{unit.get('attack_indirect_inference')}")
    result = {
        "passed": not errors,
        "rows": len(rows), "samples": len({str(row.get("sample_id")) for row in rows}),
        "policies": dict(counts), "attacker": diagnostics, "correlation": correlation,
        "errors": errors, "warnings": warnings,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.strict and errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
