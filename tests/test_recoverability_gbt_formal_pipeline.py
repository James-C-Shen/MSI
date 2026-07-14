import gzip
import json

from scripts.evaluate_recoverability_gbt_compact import _legacy
from scripts.check_recovery_teacher_shards import check_root
from scripts.run_recoverability_gbt_pipeline import STAGES, _teacher_command, build_parser
from scripts.train_recoverability_gbt import _rows


def _args(extra=None):
    return build_parser().parse_args(["--stage", "compact-smoke", *(extra or [])])


def test_formal_pipeline_gates_teacher_after_storage_estimate():
    assert STAGES.index("compact-smoke") < STAGES.index("storage-estimate")
    assert STAGES.index("storage-estimate") < STAGES.index("teacher-calibration")
    assert STAGES.index("freeze-gbt") < STAGES.index("student-test-teacher")
    assert STAGES.index("student-test-teacher") < STAGES.index("evaluate-gbt")


def test_compact_smoke_command_is_real_c16_bounded_and_has_progress_by_default():
    command = _teacher_command(_args(), "student_validation", smoke=True)
    assert command[command.index("--candidate-count") + 1] == "16"
    assert "--sample-ids" in command
    assert "--policy-names" in command
    assert "--no-progress" not in command
    assert "--smoke-fake-scorer" not in command


def test_training_reader_consumes_compact_gzip_feature_shards(tmp_path):
    path = tmp_path / "student_train" / "medqa" / "shard_000000.features.jsonl.gz"
    path.parent.mkdir(parents=True)
    expected = {"row_id": "r1", "partition": "student_train"}
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(expected) + "\n")
    assert _rows(str(tmp_path)) == [expected]


def test_legacy_baseline_applies_deterministic_observation_rule():
    row = {
        "target_features": {"action": "obfuscate", "transform_strategy": "identity_masking"},
        "deterministic_target": False, "deterministic_observation": True,
    }
    assert _legacy(row, "observation") == 1.0
    assert 0 <= _legacy(row, "target") < 1.0


def test_formal_compact_check_can_exclude_nested_smoke(tmp_path):
    from tests.compact_teacher_test_helpers import write_fixture
    write_fixture(tmp_path / "student_train" / "medqa")
    write_fixture(tmp_path / "compact_smoke" / "teacher_calibration" / "medqa")
    # The same synthetic row ID exists in both trees and is only a duplicate
    # when smoke and formal scopes are incorrectly mixed.
    assert check_root(tmp_path)["duplicate_row_ids"] == 1
    assert check_root(tmp_path, exclude_directories={"compact_smoke"})["duplicate_row_ids"] == 0
