from scripts.calibrate_recoverability_teacher_compact import build_parser
from scripts.run_recoverability_teacher_compact import (
    LOCATOR_DESCRIPTOR_COLLISION_POLICY,
    PROMPT_DESCRIPTOR_COLLISION_POLICY,
    build_parser as build_teacher_parser,
    resolve_run_identity,
)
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


def test_resume_reuses_legacy_hash_only_for_same_protocol_and_descriptor_hardening():
    existing = {
        "partition": "teacher_calibration", "candidate_count": 16,
        "git_commit": "old", "run_config_hash": "legacy-hash",
    }
    current = {
        "partition": "teacher_calibration", "candidate_count": 16,
        "git_commit": "new",
        "locator_descriptor_collision_policy": LOCATOR_DESCRIPTOR_COLLISION_POLICY,
        "prompt_descriptor_collision_policy": PROMPT_DESCRIPTOR_COLLISION_POLICY,
    }
    resolved, identity = resolve_run_identity(current, existing=existing, resume=True)
    assert resolved["run_config_hash"] == "legacy-hash"
    assert identity["reused_existing_run_config_hash"] is True
    changed = {**current, "candidate_count": 8}
    changed_resolved, changed_identity = resolve_run_identity(changed, existing=existing, resume=True)
    assert changed_resolved["run_config_hash"] != "legacy-hash"
    assert changed_identity["compatibility_reason"] == "protocol_config_mismatch"

    incompatible = {**current, "prompt_descriptor_collision_policy": "different-policy"}
    incompatible_resolved, incompatible_identity = resolve_run_identity(
        incompatible, existing=existing, resume=True,
    )
    assert incompatible_resolved["run_config_hash"] != "legacy-hash"
    assert incompatible_identity["compatibility_reason"] == "descriptor_policy_incompatible"
