import json

from te_msi.audit.recoverability_candidate_universe import (
    build_candidate_universe,
    lookup_candidate_universe,
)


def test_candidate_universe_contains_counts_but_no_candidate_strings():
    pool = {
        "version": "test_pool",
        "categories": {"age": ["21", "31", "41"], "location": ["A", "B", "C", "D"]},
        "metadata": {"pool_hash": "hash"},
    }
    artifact = build_candidate_universe(
        pool,
        attacker_profile_id="profile",
        configured_candidate_count=16,
        split_hash="split",
    )
    serialized = json.dumps(artifact)
    assert '"21"' not in serialized
    assert '"A"' not in serialized
    value = lookup_candidate_universe(
        artifact, dataset="medqa", category="age", attacker_profile_id="profile"
    )
    assert value["available_decoy_count"] == 2
    assert value["effective_candidate_count"] == 3
