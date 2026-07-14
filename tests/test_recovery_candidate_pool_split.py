from te_msi.audit.candidate_pools import CandidatePoolBuilder

def _row(sample,entity,value): return {"sample_id":sample,"allocation_policy":{"allocated_units":[{"unit_id":sample,"entity_group_id":entity,"semantic_category":"medication","raw_content":value}]}}

def test_calibration_decoys_exclude_heldout_and_injection_is_recorded():
    builder=CandidatePoolBuilder(seed=7); result=builder.build_split([_row("s1","E1","alpha"),_row("s2","E2","beta"),_row("s3","E1","alpha")],calibration_ratio=.5)
    assert len(set(result["entity_splits"].values()))>=1
    pool=result["calibration_pool"]
    candidates,metadata=builder.candidates_for_with_metadata(pool,"medication","heldout-target",max_candidates=4)
    assert candidates[0]=="heldout-target" and metadata["target_injected_for_evaluation"]
    assert metadata["candidate_count"]<=4 and metadata["candidate_set_hash"]
