from te_msi.audit.candidate_pools import CandidatePoolBuilder


def test_actual_candidate_count_is_not_static_maximum():
    pool = CandidatePoolBuilder(seed=1).build([{"sample_id": "s", "allocation_policy": {"allocated_units": [{"semantic_category": "medication", "raw_content": "aspirin"}]}}])
    candidates, metadata = CandidatePoolBuilder(seed=1).candidates_for_with_metadata(pool, "medication", "aspirin", max_candidates=16)
    assert metadata["actual_candidate_count"] == len(candidates)
    assert metadata["max_candidates"] == 16
