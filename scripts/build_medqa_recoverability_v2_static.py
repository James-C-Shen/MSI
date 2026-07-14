#!/usr/bin/env python3
"""Re-evaluate Boundary v1 policy rows with static Recoverability v2."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.recoverability_registry import RECOVERABILITY_STRATEGY_REGISTRY
from te_msi.audit.boundary_consistency import check_boundary_consistent_pipeline


def main()->int:
    p=argparse.ArgumentParser(); p.add_argument("--input",required=True); p.add_argument("--output-dir",required=True); p.add_argument("--parser-audit"); a=p.parse_args()
    output=Path(a.output_dir); output.mkdir(parents=True,exist_ok=True)
    config=FastTIEConfig(recoverability_mode="request_aware_v2",recoverability_total_component="diagnostic_only",enable_semantic_embeddings=False)
    estimator=FastTIEEstimator(config)
    rows=[]; units_out=[]; failures=[]; direct_mismatches=[]; strategy_counts=Counter(); policy_values={}
    for line_number,line in enumerate(Path(a.input).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        row=json.loads(line)
        try:
            previous={str(unit.get("unit_id")):unit.get("direct_visibility") for unit in (row.get("fast_tie") or {}).get("unit_exposures",[])}
            allocation=row.get("allocation_policy") or {}; source_units=allocation.get("allocated_units",[])
            result=estimator.estimate(task=row.get("task") or {},information_units=source_units,allocation_policy=allocation,cloud_observation=row.get("cloud_observation") or {},minimal_cloud_request=str(row.get("minimal_cloud_request") or ""),emission_manifest=row.get("request_emission_manifest") or [])
            payload=result.to_dict(); row["fast_tie"]=payload; rows.append(row)
            for unit in payload["unit_exposures"]:
                old=previous.get(str(unit.get("unit_id")))
                if old is not None and abs(float(old)-float(unit["direct_visibility"]))>1e-12: direct_mismatches.append({"sample_id":row.get("sample_id"),"policy_name":row.get("policy_name"),"unit_id":unit.get("unit_id"),"old":old,"new":unit["direct_visibility"]})
                metadata=unit.get("recoverability_metadata") or {}; strategy=str((metadata.get("metadata") or {}).get("strategy") or "")
                strategy_counts[strategy]+=1
                units_out.append({"sample_id":row.get("sample_id"),"policy_name":row.get("policy_name"),**unit})
            policy_values.setdefault(str(row.get("policy_name")),[]).extend(unit.get("observation_recoverability") for unit in payload["unit_exposures"] if unit.get("observation_recoverability") is not None)
        except Exception as exc:
            failures.append({"line":line_number,"sample_id":row.get("sample_id"),"policy_name":row.get("policy_name"),"error":f"{type(exc).__name__}: {exc}"})
    with (output/"e2e_results.jsonl").open("w",encoding="utf-8") as handle:
        for row in rows: handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    with (output/"recoverability_units.jsonl").open("w",encoding="utf-8") as handle:
        for unit in units_out: handle.write(json.dumps(unit,ensure_ascii=False,allow_nan=False)+"\n")
    available=[float(unit["observation_recoverability"]) for unit in units_out if unit.get("observation_recoverability") is not None]
    prior=[float(unit["prior_recoverability"]) for unit in units_out if unit.get("prior_recoverability") is not None]
    target=[float(unit["target_channel_recoverability"]) for unit in units_out if unit.get("target_channel_recoverability") is not None]
    deterministic=sum((unit.get("recoverability_metadata") or {}).get("source") in {"raw_value_found_in_actual_request","same_entity_visible_elsewhere"} for unit in units_out)
    summary={"sample_count":len({str(row.get("sample_id")) for row in rows}),"policy_row_count":len(rows),"failed_count":len(failures),"mention_count":len(units_out),"p_prior_available_count":len(prior),"p_target_available_count":len(target),"p_obs_available_count":len(available),"p_obs_coverage":len(available)/len(units_out) if units_out else 0,"deterministic_raw_visible_count":deterministic,"calibrated_count":sum(bool((unit.get("recoverability_metadata") or {}).get("calibrated")) for unit in units_out),"uncalibrated_count":sum(not bool((unit.get("recoverability_metadata") or {}).get("calibrated")) for unit in units_out),"mean_p_prior":sum(prior)/len(prior) if prior else None,"mean_p_target":sum(target)/len(target) if target else None,"mean_p_obs":sum(available)/len(available) if available else None,"direct_visibility_mismatch_count":len(direct_mismatches),"failures":failures}
    (output/"recoverability_v2_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    entities=[entity for row in rows for entity in row.get("fast_tie",{}).get("entity_exposures",[])]
    entity_values=[float(entity["entity_observation_probability"]) for entity in entities if entity.get("entity_observation_probability") is not None]
    (output/"entity_recoverability_summary.json").write_text(json.dumps({"mention_count":len(units_out),"entity_count":len(entities),"duplicate_entity_count":len(units_out)-len(entities),"entity_mean_p_obs":sum(entity_values)/len(entity_values) if entity_values else None,"aggregation":"max"},indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"strategy_coverage.json").write_text(json.dumps({"registry_count":len(RECOVERABILITY_STRATEGY_REGISTRY),"observed_counts":dict(strategy_counts),"unknown_count":strategy_counts.get("",0)},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    parser_audit_path = Path(a.parser_audit) if a.parser_audit else Path(a.input).parent / "parser_metrics.json"
    parser_audit = json.loads(parser_audit_path.read_text(encoding="utf-8")) if parser_audit_path.exists() else None
    boundary=check_boundary_consistent_pipeline(rows, parser_audit=parser_audit)
    (output/"request_boundary_consistency.json").write_text(json.dumps(boundary,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    legacy=[float(unit["recoverability_legacy_proxy"]) for unit in units_out if unit.get("recoverability_legacy_proxy") is not None]
    comparison={"legacy_v1_mean":sum(legacy)/len(legacy) if legacy else None,"request_aware_v2_mean":summary["mean_p_obs"],"mean_delta":summary["mean_p_obs"]-sum(legacy)/len(legacy) if legacy and available else None,"direct_visibility_mismatches":direct_mismatches,"per_policy_v2_mean":{key:sum(values)/len(values) if values else None for key,values in policy_values.items()}}
    (output/"legacy_v1_vs_v2_comparison.json").write_text(json.dumps(comparison,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    run_config={"recoverability_mode":"request_aware_v2","recoverability_total_component":"diagnostic_only","source":a.input,"cloud_api_called":False,"local_attack_model_run":False,"created_at":datetime.now(timezone.utc).isoformat()}
    (output/"run_config.json").write_text(json.dumps(run_config,indent=2)+"\n",encoding="utf-8")
    environment={"python":sys.version,"platform":platform.platform(),"conda_environment":os.environ.get("CONDA_DEFAULT_ENV"),"cwd":str(Path.cwd())}
    (output/"environment.json").write_text(json.dumps(environment,indent=2)+"\n",encoding="utf-8")
    lines=["# MedQA Recoverability v2 static report","",f"- Samples: {summary['sample_count']}",f"- Policy rows: {summary['policy_row_count']}",f"- Failures: {summary['failed_count']}",f"- p_obs coverage: {summary['p_obs_coverage']:.4f}",f"- Deterministic raw-visible mentions: {deterministic}",f"- Mean p_obs: {summary['mean_p_obs']:.4f}",f"- Direct Visibility mismatches: {len(direct_mismatches)}",f"- Calibrated / uncalibrated: {summary['calibrated_count']} / {summary['uncalibrated_count']}","","No cloud API or local attack model was invoked. Static strategy proxies are explicitly uncalibrated."]
    (output/"recoverability_v2_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return 1 if failures or direct_mismatches else 0
if __name__=="__main__": raise SystemExit(main())
