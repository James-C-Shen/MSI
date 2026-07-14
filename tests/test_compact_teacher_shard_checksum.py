from te_msi.audit.compact_teacher_store import validate_done_marker
from tests.compact_teacher_test_helpers import write_fixture


def test_checksum_corruption_invalidates_completed_shard(tmp_path):
    done, _ = write_fixture(tmp_path)
    path = tmp_path / done["scores_file"]
    path.write_bytes(path.read_bytes() + b"corrupt")
    result = validate_done_marker(tmp_path / "shard_000000.done.json")
    assert not result["valid"]
    assert "scores_checksum_mismatch" in result["failures"]
