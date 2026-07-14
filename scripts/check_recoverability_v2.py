#!/usr/bin/env python3
"""Static acceptance checks for request-aware Recoverability v2 outputs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any


def _load(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        values = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        value = json.loads(text)
        values = value if isinstance(value, list) else value.get("policy_results", [value])
    rows = []
    for value in values:
        if isinstance(value, dict) and isinstance(value.get("policy_results"), list):
            rows.extend(value["policy_results"])
        else:
            rows.append(value)
    return rows


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    counts = Counter()
    values: dict[str, list[float]] = defaultdict(list)
    groups: dict[str, Counter] = defaultdict(Counter)
    probability_names = (
        "prior_recoverability", "target_channel_recoverability", "observation_recoverability",
        "contextual_recovery_gain", "normalized_contextual_gain", "residual_over_direct",
    )
    for row_index, row in enumerate(rows):
        policy = str(row.get("policy_name") or "unknown")
        request = str(row.get("minimal_cloud_request") or "")
        fast = row.get("fast_tie") or row
        units = fast.get("unit_exposures", [])
        for unit in units:
            counts["total_mentions"] += 1
            metadata = unit.get("recoverability_metadata") or (unit.get("metadata") or {}).get("recoverability") or {}
            estimation_mode = metadata.get("mode", metadata.get("estimation_mode", "final"))
            if estimation_mode == "candidate_precompute": counts["candidate_precompute_mentions"] += 1
            else: counts["final_mode_mentions"] += 1
            identity = f"{row_index}:{policy}:{unit.get('unit_id')}"
            for name in probability_names:
                value = unit.get(name)
                if value is None: continue
                if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
                    failures.append({"check": "probability_range", "unit": identity, "field": name, "value": value})
                else: values[name].append(float(value))
            prior, target, observation = (unit.get(name) for name in probability_names[:3])
            counts["p_prior_available_count"] += int(prior is not None)
            counts["p_target_available_count"] += int(target is not None)
            counts["p_obs_available_count"] += int(observation is not None)
            if estimation_mode != "candidate_precompute":
                if not metadata.get("actual_request_available"):
                    failures.append({"check": "actual_request_available", "unit": identity})
                if not metadata.get("request_boundary_checked"):
                    failures.append({"check": "request_boundary_checked", "unit": identity})
            elif observation is not None:
                failures.append({"check": "candidate_precompute_no_observation", "unit": identity})
            raw = str(unit.get("raw_content") or "")
            if raw and raw in request:
                counts["deterministic_raw_visible_count"] += 1
                if observation != 1.0:
                    failures.append({"check": "raw_visible_observation_one", "unit": identity, "value": observation})
            warnings = metadata.get("warnings", [])
            source = str(metadata.get("source") or "")
            if source == "same_entity_visible_elsewhere": counts["same_entity_visible_count"] += 1
            if metadata.get("calibrated"):
                counts["calibrated_count"] += 1
                if not metadata.get("calibration_version") or metadata.get("support_count") is None:
                    failures.append({"check": "calibration_provenance", "unit": identity})
            else: counts["uncalibrated_count"] += 1
            if any(str(warning).startswith("unknown_recoverability_strategy") for warning in warnings):
                counts["unknown_strategy_count"] += 1
            if unit.get("action") == "retain" and raw not in request and observation == 1.0 and source not in {"fast_calibration_full_observation"}:
                failures.append({"check": "retain_not_unconditional_one", "unit": identity})
            if any(str(warning).startswith("unknown_action") for warning in warnings):
                failures.append({"check": "unknown_action", "unit": identity})
            groups[f"policy:{policy}"]["mentions"] += 1
            groups[f"action:{unit.get('action')}"]["mentions"] += 1
            groups[f"category:{unit.get('semantic_category')}"]["mentions"] += 1
            strategy = (metadata.get("metadata") or {}).get("strategy") or metadata.get("strategy")
            groups[f"strategy:{strategy}"]["mentions"] += 1
        by_entity = {str(value.get("entity_group_id")): value for value in fast.get("entity_exposures", [])}
        grouped: dict[str, list[float]] = defaultdict(list)
        for unit in units:
            if unit.get("observation_recoverability") is not None:
                grouped[str(unit.get("entity_group_id") or unit.get("unit_id"))].append(float(unit["observation_recoverability"]))
        for entity_id, mention_values in grouped.items():
            entity = by_entity.get(entity_id, {})
            if entity.get("entity_observation_probability") != max(mention_values):
                failures.append({"check": "entity_observation_max", "entity_group_id": entity_id})
    summary = dict(counts)
    summary.update({
        "mean_p_prior": _mean(values["prior_recoverability"]),
        "mean_p_target": _mean(values["target_channel_recoverability"]),
        "mean_p_obs": _mean(values["observation_recoverability"]),
        "mean_context_gain": _mean(values["contextual_recovery_gain"]),
        "mean_residual_over_direct": _mean(values["residual_over_direct"]),
    })
    return {"passed": not failures, "failure_count": len(failures), "failures": failures, "summary": summary, "groups": {key: dict(value) for key, value in groups.items()}}


def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--input",required=True); parser.add_argument("--strict",action="store_true")
    parser.add_argument("--out"); parser.add_argument("--markdown"); args=parser.parse_args()
    report=check(_load(Path(args.input)))
    if args.out:
        path=Path(args.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    if args.markdown:
        lines=["# Recoverability v2 acceptance", "", f"- Status: **{'PASS' if report['passed'] else 'FAIL'}**", f"- Failures: {report['failure_count']}", "", "## Summary", ""]
        lines.extend(f"- {key}: {value}" for key,value in report["summary"].items())
        path=Path(args.markdown); path.parent.mkdir(parents=True,exist_ok=True); path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(report["summary"],ensure_ascii=False)); return 1 if args.strict and not report["passed"] else 0


if __name__=="__main__": raise SystemExit(main())
