from __future__ import annotations

from te_msi.allocation.policy_library import (
    AbstractClinicalPolicy,
    BootstrapPolicyWrapper,
    PrivacyFirstPolicy,
    UtilityFirstPolicy,
)
from te_msi.allocation import policy_library
from te_msi.allocation import transforms
from te_msi.allocation.transforms import summarize_transform_results, transform_information_unit
from te_msi.audit.candidate_pools import CATEGORY_DECOYS
from te_msi.categories import CANONICAL_CATEGORIES
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.indirect_inference import estimate_indirect_inference
from te_msi.exposure.indirect_inference import MEDICAL_INFERENCE_GRAPH, TRAVEL_INFERENCE_GRAPH
from te_msi.exposure.joint_exposure import (
    MEDICAL_JOINT_TEMPLATES,
    TRAVEL_JOINT_TEMPLATES,
    estimate_joint_exposure,
)
from te_msi.exposure.schemas import UnitExposureFeatures
from te_msi.parser.iu_pipeline import InformationUnitPipeline
from te_msi.pipeline.action_comparison import ActionComparisonRunner
from te_msi.schemas import InformationUnit, Task
from scripts.check_category_normalization import audit_payloads


def _unit(category: str, raw: str = "HIV", dependency: float = 0.8) -> dict:
    return {
        "id": "I1",
        "raw_content": raw,
        "semantic_category": category,
        "privacy_risk": 0.9,
        "task_dependency": dependency,
    }


def test_downstream_category_tables_only_contain_canonical_values() -> None:
    policy_categories = policy_library.IDENTITY_CATEGORIES | policy_library.BASELINE_CONTEXT_CATEGORIES
    transform_categories = set(transforms.IDENTITY_ABSTRACT) | set(transforms.IDENTITY_OBFUSCATE) | set(transforms.TRAVEL_ABSTRACT)
    graph_categories = {
        category
        for edge in [*MEDICAL_INFERENCE_GRAPH, *TRAVEL_INFERENCE_GRAPH]
        for category in edge
    }
    template_categories = {
        category
        for template in [*MEDICAL_JOINT_TEMPLATES, *TRAVEL_JOINT_TEMPLATES]
        for slot in template["slots"]
        for category in slot
    }

    assert policy_categories <= CANONICAL_CATEGORIES
    assert transform_categories <= CANONICAL_CATEGORIES
    assert graph_categories <= CANONICAL_CATEGORIES
    assert template_categories <= CANONICAL_CATEGORIES
    assert set(CATEGORY_DECOYS) <= CANONICAL_CATEGORIES


def test_policy_aliases_choose_identical_actions() -> None:
    task = {"domain": "medical", "task_type": "medical_diagnosis"}
    for policy in (
        BootstrapPolicyWrapper(),
        PrivacyFirstPolicy(),
        UtilityFirstPolicy(),
        AbstractClinicalPolicy(),
    ):
        actions = {
            policy.select_action(_unit(category), task)
            for category in ("diagnosis", "Disease", "medical-condition")
        }
        assert len(actions) == 1


def test_transform_aliases_use_diagnosis_branches() -> None:
    abstract = [transform_information_unit(_unit(category), "abstract") for category in ("diagnosis", "Disease", "condition")]
    obfuscated = [transform_information_unit(_unit(category), "obfuscate") for category in ("diagnosis", "Disease", "condition")]

    assert {result.content for result in abstract} == {"a diagnosis"}
    assert {result.metadata["strategy"] for result in abstract} == {"diagnosis_semantic_abstraction"}
    assert {result.metadata["strategy"] for result in obfuscated} == {"diagnosis_system_mapping"}


def test_lab_and_task_aliases_use_same_specialized_transform_strategies() -> None:
    lab_results = [
        transform_information_unit(_unit(category, "WBC=15.2"), "obfuscate")
        for category in ("lab_result", "Lab Result", "laboratory-result", "lab")
    ]
    task_results = [
        transform_information_unit(_unit(category, "Generate treatment advice"), "abstract")
        for category in ("task_goal", "Task", "task-objective")
    ]

    assert {result.metadata["strategy"] for result in lab_results} == {"lab_value_bucketing"}
    assert {result.metadata["strategy"] for result in task_results} == {"preserve_task_goal"}
    assert {result.content for result in task_results} == {"Generate treatment advice"}


def test_aliases_do_not_increase_generic_transform_fallbacks() -> None:
    canonical = [
        transform_information_unit(_unit("diagnosis"), "abstract"),
        transform_information_unit(_unit("lab_result", "WBC=15.2"), "obfuscate"),
        transform_information_unit(_unit("task_goal", "Generate advice"), "abstract"),
    ]
    aliases = [
        transform_information_unit(_unit("Disease"), "abstract"),
        transform_information_unit(_unit("Lab Result", "WBC=15.2"), "obfuscate"),
        transform_information_unit(_unit("Task", "Generate advice"), "abstract"),
    ]

    assert summarize_transform_results(canonical)["generic_fallback_rate"] == 0.0
    assert summarize_transform_results(aliases)["generic_fallback_rate"] == 0.0


def test_indirect_inference_normalizes_source_and_target_aliases() -> None:
    score, metadata = estimate_indirect_inference(
        target_unit={"id": "I2", "semantic_category": "Disease", "raw_content": "pneumonia"},
        all_unit_base_features=[
            {
                "unit_id": "I1",
                "semantic_category": "Lab Result",
                "visible_to_cloud": True,
                "direct_visibility": 1.0,
                "recoverability": 1.0,
                "semantic_preservation": 1.0,
            }
        ],
        domain="medical",
    )

    assert score > 0.0
    assert metadata["target_category"] == "diagnosis"
    assert metadata["contributors"][0]["source_category"] == "lab_result"


def _feature(unit_id: str, category: str) -> UnitExposureFeatures:
    return UnitExposureFeatures(
        unit_id=unit_id,
        semantic_category=category,
        action="retain",
        privacy_risk=0.9,
        task_dependency=0.8,
        raw_content=category,
        transformed_content=category,
        visible_to_cloud=True,
        direct_visibility=1.0,
        recoverability=1.0,
        semantic_preservation=1.0,
        indirect_inference=0.0,
        learnable_exposure=1.0,
        sensitive_exposure=0.9,
        avoidable_exposure=0.18,
    )


def test_joint_exposure_normalizes_aliases() -> None:
    score, records = estimate_joint_exposure(
        [_feature("I1", "Person Name"), _feature("I2", "Disease")],
        domain="medical",
    )

    direct = next(record for record in records if record.template_name == "direct_identity_condition")
    assert score > 0.0
    assert direct.activated
    assert direct.matched_categories == ["person_name", "diagnosis"]


def test_joint_identity_condition_requires_an_identity_category() -> None:
    score, records = estimate_joint_exposure([_feature("I1", "Disease")], domain="medical")
    direct = next(record for record in records if record.template_name == "direct_identity_condition")

    assert score == 0.0
    assert not direct.activated


def test_hospital_to_name_aliases_match_existing_indirect_edge() -> None:
    score, metadata = estimate_indirect_inference(
        target_unit={"id": "I2", "semantic_category": "Name", "raw_content": "Alice"},
        all_unit_base_features=[
            {
                "unit_id": "I1",
                "semantic_category": "Medical Institution",
                "visible_to_cloud": True,
                "direct_visibility": 1.0,
                "recoverability": 1.0,
                "semantic_preservation": 1.0,
            }
        ],
        domain="medical",
    )

    assert score > 0.0
    assert metadata["contributors"][0]["edge_weight"] == 0.05


class _StaticExtractor:
    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        return [InformationUnit("R1", "HIV", "Disease", start=0, end=3)]


def test_parser_public_exit_normalizes_and_preserves_original() -> None:
    task, units = InformationUnitPipeline(
        regex_extractor=_StaticExtractor(),
        gliner_extractor=None,
        semantic_parser=None,
    ).parse_with_task("HIV", Task("t", "open_ended_chat", "classify", domain="general"))

    assert units[0].semantic_category == "diagnosis"
    assert units[0].metadata["original_semantic_category"] == "Disease"
    assert task.metadata["category_normalization_summary"]["alias_applied_count"] == 1


def test_fast_tie_outputs_canonical_categories_and_metadata() -> None:
    source = _unit("Disease")
    allocated = {
        "unit_id": "I1",
        "raw_content": "HIV",
        "semantic_category": "medical-condition",
        "privacy_risk": 0.9,
        "task_dependency": 0.8,
        "action": "retain",
        "transformed_content": "HIV",
        "visible_to_cloud": True,
        "metadata": {"transform": {"strategy": "raw_content"}},
    }
    config = FastTIEConfig(
        enable_semantic_embeddings=False,
        enable_indirect_inference=False,
        enable_joint_exposure=False,
        enable_metadata_exposure=False,
    )
    result = FastTIEEstimator(config=config).estimate(
        task={"domain": "medical", "task_type": "medical_diagnosis"},
        information_units=[source],
        allocation_policy={"allocated_units": [allocated]},
        cloud_observation={"visible_information_units": []},
        minimal_cloud_request="[diagnosis] HIV",
    )

    assert result.unit_exposures[0].semantic_category == "diagnosis"
    assert result.unit_exposures[0].metadata["category_normalization"]["original"] == "Disease"
    assert result.metadata["category_normalization_summary"]["alias_applied_count"] == 1


def test_action_comparison_with_english_aliases() -> None:
    units = [
        {**_unit("Name", "Alice", 0.05), "id": "I1"},
        {**_unit("Medical Institution", "General Hospital", 0.4), "id": "I2"},
        {**_unit("Disease", "pneumonia", 0.9), "id": "I3"},
        {**_unit("Lab Result", "WBC 15.2", 0.9), "id": "I4"},
        {**_unit("Task", "choose a diagnosis", 1.0), "id": "I5", "privacy_risk": 0.1},
    ]
    parsed = {
        "task": {
            "task_id": "aliases",
            "task_type": "medical_diagnosis",
            "instruction": "choose a diagnosis",
            "domain": "medical",
        },
        "information_units": units,
    }
    result = ActionComparisonRunner(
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
        prompt="Alice at General Hospital has pneumonia and WBC 15.2.",
        task_type="medical_diagnosis",
        instruction="choose a diagnosis",
        domain="medical",
        policy_names=["all_retain", "privacy_first", "abstract_clinical"],
        parsed_input=parsed,
    )

    assert {unit["semantic_category"] for unit in result["information_units"]} == {
        "person_name", "hospital", "diagnosis", "lab_result", "task_goal"
    }
    assert result["comparison_summary"]["highest_fast_tie_policy"] == "all_retain"
    by_policy = {item["policy_name"]: item for item in result["policy_results"]}
    all_retain = by_policy["all_retain"]["fast_tie"]
    assert all_retain["joint_exposure"] > 0.0
    assert any(
        unit["indirect_inference"] > 0.0
        for unit in all_retain["unit_exposures"]
    )
    strategies = {
        unit["metadata"]["transform"]["strategy"]
        for name in ("privacy_first", "abstract_clinical")
        for unit in by_policy[name]["allocation_policy"]["allocated_units"]
        if unit["semantic_category"] in {"diagnosis", "lab_result"}
    }
    assert "default_obfuscation" not in strategies
    for policy_result in result["policy_results"]:
        request = policy_result["minimal_cloud_request"]
        assert "original_semantic_category" not in request
        assert "Medical Institution" not in request
        assert all(
            "metadata" not in unit
            for unit in policy_result["cloud_observation"]["visible_information_units"]
        )


def test_check_script_handles_single_units_and_task_context() -> None:
    single_report, single_normalized = audit_payloads(
        [{"id": "I1", "raw_content": "Alice", "semantic_category": "Name"}]
    )
    assert single_report["canonical_count"] == 1
    assert single_normalized[0]["semantic_category"] == "person_name"

    record = {
        "task": {"domain": "travel", "task_type": "travel_planning"},
        "information_units": [
            {"id": "I2", "raw_content": "departure on July 20", "semantic_category": "Date"}
        ],
    }
    report, normalized = audit_payloads([record])
    assert report["unknown_count"] == 0
    assert normalized[0]["information_units"][0]["semantic_category"] == "travel_date"
