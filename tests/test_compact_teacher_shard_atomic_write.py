from te_msi.audit.compact_teacher_store import scan_teacher_shards
from tests.compact_teacher_test_helpers import write_fixture


def test_only_done_marker_makes_shard_resumable_and_no_tmp_remains(tmp_path):
    (tmp_path / "shard_000001.scores.npz.tmp").write_bytes(b"partial")
    before = scan_teacher_shards(tmp_path)
    assert before["valid_shards"] == []
    assert before["temporary_files"]
    write_fixture(tmp_path)
    after = scan_teacher_shards(tmp_path, run_config_hash="run-hash")
    assert after["resume_skip_shard_ids"] == [0]
    assert not list(tmp_path.glob("shard_000000*.tmp"))
