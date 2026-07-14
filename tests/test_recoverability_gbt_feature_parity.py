from te_msi.audit.recoverability_candidate_universe import build_candidate_universe
from te_msi.exposure.recoverability_features import (
    extract_recoverability_features_from_audit_row,
    extract_recoverability_features_from_runtime,
)


def _fixture():
    source = {
        "id": "I1", "raw_content": "Alice 42", "semantic_category": "person_name",
        "entity_group_id": "E1",
    }
    allocated = {
        "unit_id": "I1", "mention_id": "I1", "entity_group_id": "E1",
        "raw_content": "Alice 42", "transformed_content": "A*** 42",
        "semantic_category": "person_name", "action": "obfuscate", "visible_to_cloud": True,
        "metadata": {"transform": {"strategy": "mask_partial"}},
    }
    manifest = [{
        "unit_id": "I1", "mention_id": "I1", "entity_group_id": "E1",
        "emission_status": "emitted", "request_span": [10, 17], "request_occurrence_count": 1,
    }]
    row = {
        "dataset": "sharegpt", "sample_id": "sharegpt_1", "policy_name": "privacy_first",
        "task": {"domain": "open_domain", "task_type": "chat"},
        "information_units": [source], "allocation_policy": {"allocated_units": [allocated]},
        "minimal_cloud_request": "Please discuss A*** 42", "request_emission_manifest": manifest,
    }
    audit = {"audit_tie": {"unit_exposures": [{"unit_id": "I1", "direct_visibility": 0.5, "metadata": {}}]}}
    pool = {"version": "p", "categories": {"person_name": [str(i) for i in range(20)]}, "metadata": {"pool_hash": "h"}}
    universe = build_candidate_universe(pool, attacker_profile_id="profile", configured_candidate_count=16, split_hash="s")
    return row, audit, source, allocated, manifest, universe


def test_audit_and_runtime_feature_extraction_are_identical():
    row, audit, source, allocated, manifest, universe = _fixture()
    audit_features = extract_recoverability_features_from_audit_row(
        row, audit, unit_id="I1", candidate_universe=universe, attacker_profile_id="profile"
    )
    runtime_features = extract_recoverability_features_from_runtime(
        task=row["task"], source_unit=source, allocated_unit=allocated,
        minimal_cloud_request=row["minimal_cloud_request"], emission_manifest=manifest,
        all_source_units=[source], all_allocated_units=[allocated], candidate_universe=universe,
        attacker_profile_id="profile", dataset="sharegpt", direct_visibility=0.5,
        direct_visibility_metadata=None,
    )
    assert audit_features == runtime_features
