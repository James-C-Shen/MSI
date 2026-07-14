from te_msi.audit.compact_teacher_store import validate_safe_metadata
from tests.compact_teacher_test_helpers import target


def test_safe_target_stores_request_hash_not_request_payload():
    metadata = target()["metadata"]
    assert metadata["request_hash"]
    assert "request" not in metadata and "request_text" not in metadata
    assert validate_safe_metadata(metadata) == []
