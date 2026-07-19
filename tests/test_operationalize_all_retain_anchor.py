import runpy


def test_open_all_retain_is_a_self_reference_without_a_judge() -> None:
    module = runpy.run_path("scripts/run_operationalize_dm_benchmark.py")
    result = module["_utility"](
        {"dataset": "wildchat", "prompt": "hello"},
        "all_retain",
        "reference answer",
        "",
        None,
    )
    assert result["task_score"] == 1.0
    assert result["evaluation"]["reference_policy"] == "self_all_retain_anchor"
