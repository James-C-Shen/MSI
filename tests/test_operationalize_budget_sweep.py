from pathlib import Path

from scripts.run_operationalize_dm_budget_sweep import _summary_record


def test_summary_record_marks_resumed_budget_and_cache_state() -> None:
    summary = {
        "successful_samples": 40,
        "failed_samples": 0,
        "cloud_backend": {"cache": {"initial_entries": 0, "writes": 10}},
        "open_utility_judge": {"api_calls": 5, "cache": {"initial_entries": 0}},
        "audit_rerank": {"attacker": {"cache": {"initial_entries": 0, "writes": 7}}},
    }

    record = _summary_record(8, Path("budget_8"), summary, "isolated", resumed=True)

    assert record["budget"] == 8
    assert record["resumed"] is True
    assert record["cache_mode"] == "isolated"
    assert record["audit_cache"]["writes"] == 7
