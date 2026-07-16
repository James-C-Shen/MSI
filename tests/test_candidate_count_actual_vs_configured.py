from te_msi.audit.candidate_pools import CandidatePoolBuilder


def test_actual_candidate_count_is_not_static_maximum():
    pool = CandidatePoolBuilder(seed=1).build([{"sample_id": "s", "allocation_policy": {"allocated_units": [{"semantic_category": "medication", "raw_content": "aspirin"}]}}])
    candidates, metadata = CandidatePoolBuilder(seed=1).candidates_for_with_metadata(pool, "medication", "aspirin", max_candidates=16)
    assert metadata["actual_candidate_count"] == len(candidates)
    assert metadata["max_candidates"] == 16


def test_vital_sign_pool_has_deterministic_decoys_without_source_examples():
    pool = CandidatePoolBuilder(seed=1).build([])

    candidates, metadata = CandidatePoolBuilder(seed=1).candidates_for_with_metadata(
        pool,
        "vital_sign",
        "temperature is 38°C",
        max_candidates=16,
    )

    assert metadata["actual_candidate_count"] == len(candidates) >= 3
    assert candidates[0] == "temperature is 38°C"


def test_generic_canonical_category_has_deterministic_decoys_without_source_examples():
    pool = CandidatePoolBuilder(seed=1).build([])

    candidates, metadata = CandidatePoolBuilder(seed=1).candidates_for_with_metadata(
        pool,
        "companion",
        "my wife",
        max_candidates=16,
    )

    assert metadata["actual_candidate_count"] == len(candidates) >= 3
    assert candidates[0] == "my wife"
