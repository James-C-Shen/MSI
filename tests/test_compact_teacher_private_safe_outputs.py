import json

from scripts.check_recovery_teacher_shards import check_root
from tests.compact_teacher_test_helpers import write_fixture


def test_checker_separates_private_dictionary_from_safe_shards(tmp_path):
    done, dictionary = write_fixture(tmp_path)
    private = tmp_path / "private" / "candidate_dictionary.jsonl.gz"
    dictionary.write_private(private)
    result = check_root(tmp_path)
    assert result["passed"]
    assert result["unsafe_safe_artifact_fields"] == []
    assert result["prompt_request_repeated_payload_count"] == 0
    assert result["token_level_full_run_payload_count"] == 0
    assert result["private_candidate_dictionary_exists"]
