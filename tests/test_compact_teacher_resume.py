from te_msi.audit.compact_teacher_store import scan_teacher_shards
from tests.compact_teacher_test_helpers import write_fixture


def test_resume_skips_only_checksum_and_config_compatible_shards(tmp_path):
    write_fixture(tmp_path, run_hash="one")
    compatible = scan_teacher_shards(tmp_path, run_config_hash="one")
    incompatible = scan_teacher_shards(tmp_path, run_config_hash="two")
    assert compatible["resume_skip_shard_ids"] == [0]
    assert incompatible["resume_skip_shard_ids"] == []
    assert incompatible["invalid_shards"][0]["failures"] == ["run_config_hash_mismatch"]
