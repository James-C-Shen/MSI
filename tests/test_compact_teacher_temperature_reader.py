from te_msi.audit.compact_teacher_store import iter_temperature_records
from tests.compact_teacher_test_helpers import write_fixture


def test_temperature_reader_uses_only_valid_scores_and_deterministic_marker(tmp_path):
    write_fixture(tmp_path, deterministic=True)
    records = list(iter_temperature_records(tmp_path))
    assert [record["channel"] for record in records] == ["prior", "target_channel", "full_observation"]
    assert len(records[0]["scores"]) == 4
    assert records[0]["correct_index"] == 1
    assert records[2]["deterministic"] is True
    assert records[2]["scores"] == []
