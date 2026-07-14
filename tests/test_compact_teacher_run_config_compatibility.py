from scripts.calibrate_recoverability_teacher_compact import build_parser
from scripts.run_recoverability_teacher_compact import build_parser as build_teacher_parser
from te_msi.audit.compact_teacher_store import validate_done_marker
from tests.compact_teacher_test_helpers import write_fixture


def test_done_marker_rejects_different_resolved_run_config(tmp_path):
    done, _ = write_fixture(tmp_path, run_hash="resolved-a")
    assert validate_done_marker(tmp_path / "shard_000000.done.json", run_config_hash="resolved-a")["valid"]
    result = validate_done_marker(tmp_path / "shard_000000.done.json", run_config_hash="resolved-b")
    assert not result["valid"]
    assert "run_config_hash_mismatch" in result["failures"]


def test_temperature_cli_does_not_require_student_validation():
    args = build_parser().parse_args([
        "--teacher-calibration-root", "calibration",
        "--model-revision", "model",
        "--split-hash", "split",
    ])
    assert args.validation_root is None
    assert args.resume is False


def test_teacher_cli_exposes_bounded_policy_filter_for_real_smoke():
    args = build_teacher_parser().parse_args([
        "--input", "rows.jsonl", "--candidate-pools", "pool.json",
        "--partition", "teacher_calibration", "--model-path", "model",
        "--policy-names", "privacy_first", "operationalize_redact",
    ])
    assert args.policy_names == ["privacy_first", "operationalize_redact"]
