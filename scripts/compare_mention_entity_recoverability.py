#!/usr/bin/env python3
"""Compare mention and max-aggregated entity Recoverability."""

from __future__ import annotations
import argparse,json
from collections import defaultdict
from pathlib import Path

def main()->int:
    p=argparse.ArgumentParser(); p.add_argument("--input",required=True); p.add_argument("--output",required=True); a=p.parse_args()
    rows=[json.loads(line) for line in Path(a.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    mention=[]; entity=[]; per_policy=defaultdict(lambda:{"mention":[],"entity":[]}); per_category=defaultdict(lambda:{"mention":[],"entity":[]})
    for row in rows:
        fast=row.get("fast_tie",{}); policy=str(row.get("policy_name","unknown"))
        for unit in fast.get("unit_exposures",[]):
            value=unit.get("observation_recoverability")
            if value is not None: mention.append(float(value)); per_policy[policy]["mention"].append(float(value)); per_category[str(unit.get("semantic_category"))]["mention"].append(float(value))
        for record in fast.get("entity_exposures",[]):
            value=record.get("entity_observation_probability")
            if value is not None: entity.append(float(value)); per_policy[policy]["entity"].append(float(value))
    mean=lambda x:sum(x)/len(x) if x else None
    result={"mention_count":len(mention),"entity_count":len(entity),"duplicate_entity_count":len(mention)-len(entity),"mention_mean_p_obs":mean(mention),"entity_mean_p_obs":mean(entity),"mean_delta":(mean(entity)-mean(mention)) if mention and entity else None,"per_policy":{k:{"mention_mean":mean(v["mention"]),"entity_mean":mean(v["entity"])} for k,v in per_policy.items()},"per_category":{k:{"mention_mean":mean(v["mention"]),"entity_mean":mean(v["entity"])} for k,v in per_category.items()}}
    path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8"); return 0
if __name__=="__main__": raise SystemExit(main())
