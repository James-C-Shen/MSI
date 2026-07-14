from scripts.estimate_recovery_teacher_storage import estimate_storage
from tests.compact_teacher_test_helpers import write_fixture


def test_storage_estimator_projects_measured_bytes_and_enforces_margin(tmp_path):
    write_fixture(tmp_path)
    enough = estimate_storage(
        tmp_path, projected_targets=1000, available_disk_bytes=20 * 1024**3,
        original_estimated_bytes=10 * 1024**3,
    )
    assert enough["measurement"]["total_core_bytes_per_target"] > 0
    assert enough["projection"]["compact_estimated_bytes"] < enough["projection"]["original_estimated_bytes"]
    assert enough["projection"]["disk_budget_pass"]
    blocked = estimate_storage(
        tmp_path, projected_targets=1000, available_disk_bytes=1024,
        original_estimated_bytes=10 * 1024**3,
    )
    assert not blocked["projection"]["disk_budget_pass"]
    assert blocked["projection"]["additional_bytes_required"] > 0
