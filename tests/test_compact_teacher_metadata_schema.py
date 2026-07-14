import gzip
import json

import pytest

from te_msi.audit.compact_teacher_store import CandidateDictionary, validate_safe_metadata, write_teacher_shard
from tests.compact_teacher_test_helpers import target, write_fixture


def test_default_metadata_contains_no_sensitive_payload_fields(tmp_path):
    done, _ = write_fixture(tmp_path)
    with gzip.open(tmp_path / done["metadata_file"], "rt", encoding="utf-8") as handle:
        metadata = json.loads(handle.readline())
    assert validate_safe_metadata(metadata) == []
    serialized = json.dumps(metadata).lower()
    for forbidden in ("prompt_text", "request_text", "raw_content", "transformed_content", "candidate_text", "token_logprobs"):
        assert forbidden not in serialized


def test_writer_rejects_unsafe_metadata_before_done_marker(tmp_path):
    value = target()
    value["metadata"]["raw_content"] = "private"
    with pytest.raises(ValueError, match="Unsafe fields"):
        write_teacher_shard(
            tmp_path, shard_id=0, partition="student_train", dataset="medqa",
            targets=[value], candidate_dictionary=CandidateDictionary(),
            run_config_hash="h", git_commit="g",
        )
    assert not list(tmp_path.glob("*.done.json"))
