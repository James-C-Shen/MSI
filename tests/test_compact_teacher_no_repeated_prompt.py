from te_msi.audit.compact_teacher_store import validate_safe_metadata
from tests.compact_teacher_test_helpers import target


def test_safe_target_stores_prompt_hashes_not_prompt_payloads():
    metadata = target()["metadata"]
    assert metadata["prompt_hash_prior"] and metadata["prompt_hash_target"]
    assert "prompt" not in metadata and "prompt_text" not in metadata
    assert validate_safe_metadata(metadata) == []
