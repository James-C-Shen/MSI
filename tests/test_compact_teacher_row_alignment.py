import pytest

from te_msi.audit.compact_teacher_store import iter_teacher_shards
from tests.compact_teacher_test_helpers import write_fixture


def test_reader_rejects_metadata_score_row_misalignment(tmp_path):
    done, _ = write_fixture(tmp_path)
    # The checksum check catches any post-commit alignment mutation first.
    metadata = tmp_path / done["metadata_file"]
    metadata.write_bytes(metadata.read_bytes() + b"x")
    with pytest.raises(ValueError, match="Invalid compact Teacher shard"):
        next(iter_teacher_shards(tmp_path))
