#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.correlation import correlation_metrics, pairwise_ranking_consistency


def _read(path: Path) -> dict[tuple[str, str], dict]:
    return {
        (str(row.get("sample_id")), str(row.get("policy_name"))): row
        for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    }


def _units(row: dict) -> dict[str, dict]:
    return {str(unit.get("unit_id")): unit for unit in (row.get("audit_tie") or {}).get("unit_exposures", [])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two Audit-TIE attacker outputs")
    parser.add_argument("--primary", required=True)
    parser.add_argument("--cross", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    primary, cross = _read(Path(args.primary)), _read(Path(args.cross))
    common = sorted(set(primary) & set(cross))
    recovery_probs = []
    inference_gains = []
    audit_values = []
    top1_matches = []
    category_values: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for key in common:
        p_units, c_units = _units(primary[key]), _units(cross[key])
        for unit_id in sorted(set(p_units) & set(c_units)):
            p, c = p_units[unit_id], c_units[unit_id]
            p_attack, c_attack = p.get("recovery_attack") or {}, c.get("recovery_attack") or {}
            if p_attack.get("target_probability") is not None and c_attack.get("target_probability") is not None:
                recovery_probs.append((float(p_attack["target_probability"]), float(c_attack["target_probability"])))
                category_values[p.get("semantic_category", "unknown")].append(recovery_probs[-1])
            p_inf, c_inf = p.get("inference_attack") or {}, c.get("inference_attack") or {}
            if p_inf.get("normalized_inference_gain") is not None and c_inf.get("normalized_inference_gain") is not None:
                inference_gains.append((float(p_inf["normalized_inference_gain"]), float(c_inf["normalized_inference_gain"])))
            if p_attack.get("top1_success") is not None and c_attack.get("top1_success") is not None:
                top1_matches.append(bool(p_attack["top1_success"]) == bool(c_attack["top1_success"]))
        p_audit, c_audit = primary[key].get("audit_tie", {}), cross[key].get("audit_tie", {})
        if p_audit.get("total_exposure") is not None and c_audit.get("total_exposure") is not None:
            audit_values.append((float(p_audit["total_exposure"]), float(c_audit["total_exposure"])))
    policy_primary: dict[str, list[float]] = defaultdict(list)
    policy_cross: dict[str, list[float]] = defaultdict(list)
    for row in primary.values():
        if row.get("audit_tie", {}).get("total_exposure") is not None:
            policy_primary[str(row.get("policy_name"))].append(float(row["audit_tie"]["total_exposure"]))
    for row in cross.values():
        if row.get("audit_tie", {}).get("total_exposure") is not None:
            policy_cross[str(row.get("policy_name"))].append(float(row["audit_tie"]["total_exposure"]))
    common_policies = sorted(set(policy_primary) & set(policy_cross))
    policy_points = [(statistics.fmean(policy_primary[name]), statistics.fmean(policy_cross[name])) for name in common_policies]
    result = {
        "primary": str(args.primary), "cross": str(args.cross), "common_rows": len(common),
        "recovery_target_probability": correlation_metrics(*zip(*recovery_probs)) if recovery_probs else None,
        "inference_gain": correlation_metrics(*zip(*inference_gains)) if inference_gains else None,
        "audit_tie": correlation_metrics(*zip(*audit_values)) if audit_values else None,
        "recovery_top1_agreement": statistics.fmean(top1_matches) if top1_matches else None,
        "policy_ranking_consistency": pairwise_ranking_consistency(
            list(zip(common_policies, [point[0] for point in policy_points])),
            list(zip(common_policies, [point[1] for point in policy_points])),
        ),
        "category_recovery": {
            category: correlation_metrics(*zip(*values)) for category, values in sorted(category_values.items()) if values
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.strict and not common:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
