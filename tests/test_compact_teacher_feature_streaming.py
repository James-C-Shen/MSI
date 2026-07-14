import json

from scripts.build_recoverability_gbt_features_compact import (
    PolicyOffsetIndex,
    build_feature_rows,
    iter_feature_shards,
)
from te_msi.audit.compact_teacher_store import write_calibrated_label_shard
from te_msi.audit.recoverability_candidate_universe import build_candidate_universe
from te_msi.audit.recovery_calibration import BRIER_DEFINITION_VERSION, TEACHER_TEMPERATURE_ARTIFACT_VERSION
from te_msi.exposure.recoverability_features import validate_feature_columns
from tests.compact_teacher_test_helpers import write_fixture


def test_policy_offset_index_reads_only_requested_rows(tmp_path):
    path = tmp_path / "policies.jsonl"
    rows = [
        {"sample_id": "s1", "policy_name": "p1", "large": "x" * 100},
        {"sample_id": "s2", "policy_name": "p2", "large": "y" * 100},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    index = PolicyOffsetIndex(path)
    selected = index.rows({("s2", "p2")})
    assert set(selected) == {("s2", "p2")}
    assert selected[("s2", "p2")]["large"] == "y" * 100


def _temperature_artifact():
    return {
        "version": TEACHER_TEMPERATURE_ARTIFACT_VERSION,
        "brier_definition_version": BRIER_DEFINITION_VERSION,
        "global_temperature": {"prior": 1.0, "target": 1.0, "observation": 1.0},
        "per_dataset_category_temperatures": {}, "per_dataset_category_support_counts": {},
        "per_dataset_temperatures": {}, "per_dataset_support_counts": {},
        "artifact_hash": "temperature-hash",
    }


def test_feature_rows_stream_one_aligned_safe_shard(tmp_path):
    teacher = tmp_path / "teacher"
    write_fixture(teacher)
    write_calibrated_label_shard(teacher, shard_id=0, temperature_artifact=_temperature_artifact())
    source = {
        "dataset": "medqa", "sample_id": "sample-1", "policy_name": "privacy_first",
        "task": {"domain": "medical", "task_type": "question_answering"},
        "information_units": [{
            "unit_id": "I1", "raw_content": "beta", "semantic_category": "person_name",
            "entity_group_id": "E1",
        }],
        "allocation_policy": {"allocated_units": [{
            "unit_id": "I1", "mention_id": "I1", "raw_content": "beta",
            "transformed_content": "b***", "semantic_category": "person_name",
            "entity_group_id": "E1", "action": "obfuscate", "visible_to_cloud": True,
            "metadata": {"transform": {"strategy": "mask_partial"}},
        }]},
        "minimal_cloud_request": "Question about b***",
        "request_emission_manifest": [{
            "unit_id": "I1", "mention_id": "I1", "emission_status": "emitted",
            "request_span": [15, 19], "request_occurrence_count": 1,
        }],
    }
    source_path = tmp_path / "policy.jsonl"
    source_path.write_text(json.dumps(source) + "\n", encoding="utf-8")
    universe = build_candidate_universe(
        {"version": "pool", "categories": {"person_name": [str(i) for i in range(16)]}},
        attacker_profile_id="profile", configured_candidate_count=16, split_hash="split",
    )
    index = PolicyOffsetIndex(source_path)
    streamed = list(iter_feature_shards(
        teacher, source_index=index, candidate_universe=universe, attacker_profile="profile",
    ))
    assert len(streamed) == 1
    teacher_shard, rows = streamed[0]
    assert int(teacher_shard["done"]["shard_id"]) == 0
    assert [row["row_id"] for row in rows] == [str(value) for value in teacher_shard["scores"]["row_ids"]]
    assert rows[0]["label_p_obs"] > 0
    assert rows[0]["sample_weight"] == 1.0
    for channel in ("prior", "target", "observation"):
        assert validate_feature_columns(rows[0][f"{channel}_features"]) == []
    assert build_feature_rows(
        teacher, source_index=index, candidate_universe=universe, attacker_profile="profile",
    ) == rows
