import gzip
import json

from te_msi.audit.compact_teacher_store import CandidateDictionary


def test_candidate_dictionary_deduplicates_text_and_is_private(tmp_path):
    dictionary = CandidateDictionary()
    first = dictionary.add(" Alice ", category="person_name", pool_source="train", pool_version="v1")
    second = dictionary.add("alice", category="person_name", pool_source="train", pool_version="v1")
    assert first == second
    assert len(dictionary) == 1
    path = tmp_path / "private" / "candidate_dictionary.jsonl.gz"
    dictionary.write_private(path)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        row = json.loads(handle.readline())
    assert row["candidate_id"] == first
    assert row["candidate_hash"]
    assert row["normalized_candidate"] == "alice"
