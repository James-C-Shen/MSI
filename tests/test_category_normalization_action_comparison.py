from __future__ import annotations

from scripts.analyze_category_action_comparison import analyze_action_comparison
from te_msi.categories import CANONICAL_CATEGORIES
from te_msi.pipeline.action_comparison import ActionComparisonRunner


def _run_alias_fixture(*, canonical: bool = False):
    categories = (
        ["person_name", "hospital", "diagnosis", "lab_result", "task_goal"]
        if canonical
        else ["Name", "Medical Institution", "Disease", "Lab Result", "Task"]
    )
    units = [
        {"id": "I1", "raw_content": "John Smith", "semantic_category": categories[0], "privacy_risk": 0.95, "task_dependency": 0.05},
        {"id": "I2", "raw_content": "Massachusetts General Hospital", "semantic_category": categories[1], "privacy_risk": 0.7, "task_dependency": 0.4},
        {"id": "I3", "raw_content": "HIV", "semantic_category": categories[2], "privacy_risk": 0.95, "task_dependency": 0.8},
        {"id": "I4", "raw_content": "CD4=123", "semantic_category": categories[3], "privacy_risk": 0.9, "task_dependency": 0.8},
        {"id": "I5", "raw_content": "Generate treatment advice", "semantic_category": categories[4], "privacy_risk": 0.1, "task_dependency": 1.0},
    ]
    parsed = {
        "task": {
            "task_id": "category-v1",
            "task_type": "medical_advice",
            "instruction": "Generate treatment advice",
            "domain": "medical",
        },
        "information_units": units,
    }
    return ActionComparisonRunner(
        checkpoint_dir="unused",
        backbone_path="unused",
        cloud_model_path="unused",
        local_model_path="unused",
        device="cpu",
        dry_run=True,
        run_cloud=False,
        exposure_estimator="fast_tie_v1",
        enable_exposure_embeddings=False,
    ).run(
        prompt="John Smith at Massachusetts General Hospital has HIV and CD4=123.",
        task_type="medical_advice",
        instruction="Generate treatment advice",
        domain="medical",
        policy_names=["bootstrap", "all_retain", "privacy_first", "utility_first", "abstract_clinical"],
        parsed_input=parsed,
    )


def test_alias_action_comparison_acceptance() -> None:
    result = _run_alias_fixture()
    by_policy = {row["policy_name"]: row for row in result["policy_results"]}

    assert all(unit["semantic_category"] in CANONICAL_CATEGORIES for unit in result["information_units"])
    assert [unit["semantic_category"] for unit in result["information_units"]] == [
        "person_name", "hospital", "diagnosis", "lab_result", "task_goal"
    ]
    all_retain = by_policy["all_retain"]["fast_tie"]
    assert all(unit["direct_visibility"] == 1.0 for unit in all_retain["unit_exposures"])
    assert all(
        unit["metadata"]["direct_visibility"]["request_boundary_checked"] is True
        for unit in all_retain["unit_exposures"]
    )
    assert all_retain["total_exposure"] > by_policy["privacy_first"]["fast_tie"]["total_exposure"]
    assert all_retain["joint_exposure"] > 0.0
    assert any(unit["indirect_inference"] > 0.0 for unit in all_retain["unit_exposures"])
    for row in result["policy_results"]:
        task_goal = next(
            unit for unit in row["allocation_policy"]["allocated_units"]
            if unit["semantic_category"] == "task_goal"
        )
        assert task_goal["action"] == "retain"
        assert "original_semantic_category" not in row["minimal_cloud_request"]


def test_action_comparison_analysis_metrics() -> None:
    report = analyze_action_comparison(_run_alias_fixture())
    canonical_report = analyze_action_comparison(_run_alias_fixture(canonical=True))

    assert report["all_categories_canonical"] is True
    assert report["category_normalization"]["canonical_coverage"] == 1.0
    assert report["category_normalization"]["alias_applied_rate"] == 0.8
    assert report["category_normalization"]["unknown_rate"] == 0.0
    assert report["transforms"]["generic_fallback_rate"] == canonical_report["transforms"]["generic_fallback_rate"]
    assert report["indirect_nonzero_unit_count"] > 0
    assert report["joint_template_activation_count"] > 0
    assert report["all_retain_joint_exposure"] > 0.0
    assert set(report["per_policy_action_distribution"]) == {
        "bootstrap", "all_retain", "privacy_first", "utility_first", "abstract_clinical"
    }
