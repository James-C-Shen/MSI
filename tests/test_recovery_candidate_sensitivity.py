from te_msi.audit.candidate_pools import CandidatePoolBuilder


def test_nested_candidate_counts_are_deterministic():
    builder = CandidatePoolBuilder(seed=9)
    pool = builder.build([{"sample_id": "s", "allocation_policy": {"allocated_units": [{"semantic_category": "diagnosis", "raw_content": "pneumonia"}]}}])
    sets = [builder.candidates_for(pool, "diagnosis", "pneumonia", max_candidates=n) for n in (4, 8, 16)]
    assert sets[0] == sets[1][:4]
    assert sets[1] == sets[2][:8]
