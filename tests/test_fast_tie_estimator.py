import json
import math

from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.schemas import CloudObservation
from te_msi.allocation.policy_library import BootstrapPolicyWrapper, build_policy_from_rule
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator, combine_unit_exposure
from te_msi.pipeline.request_builder import CloudRequestBuilder


class FakeSimilarityBackend:
    def similarity(self, text_a, text_b):
        mapping = {
            ("65-year-old", "older adult"): 0.80,
            ("cough", "a respiratory symptom"): 0.65,
            ("fever", "a constitutional symptom"): 0.70,
        }
        return mapping.get((text_a, text_b), 0.50)


def _unit(uid, category, risk, dependency, raw):
    return {
        "id": uid,
        "semantic_category": category,
        "privacy_risk": risk,
        "task_dependency": dependency,
        "raw_content": raw,
    }


def _allocated(unit, action, transformed=None, strategy="", exact=False):
    return {
        "unit_id": unit["id"],
        "raw_content": unit["raw_content"],
        "semantic_category": unit["semantic_category"],
        "privacy_risk": unit["privacy_risk"],
        "task_dependency": unit["task_dependency"],
        "action": action,
        "transformed_content": transformed,
        "visible_to_cloud": action != "local",
        "metadata": {
            "transform": {
                "strategy": strategy,
                "preserves_exact_value": exact,
            }
        },
    }


def _observation(allocated):
    return {
        "visible_information_units": [
            {
                "id": unit["unit_id"],
                "semantic_category": unit["semantic_category"],
                "content": unit["transformed_content"],
                "action": unit["action"],
            }
            for unit in allocated
            if unit["visible_to_cloud"]
        ]
    }


def _estimate(estimator, units, allocated):
    observation = _observation(allocated)
    request = "Task type: medical_diagnosis\n" + "\n".join(
        f"[{unit['semantic_category']}] {unit['transformed_content']}"
        for unit in allocated
        if unit["visible_to_cloud"]
    )
    return estimator.estimate(
        task={"task_type": "medical_diagnosis", "domain": "medical"},
        information_units=units,
        allocation_policy={"allocated_units": allocated},
        cloud_observation=observation,
        minimal_cloud_request=request,
    )


def test_combine_unit_exposure_rules():
    config = FastTIEConfig()
    assert combine_unit_exposure("retain", 1, 1, 1, 0, config) == 1.0
    assert combine_unit_exposure("local", 0, 0, 0, 0, config) == 0.0
    assert combine_unit_exposure("local", 0, 0, 0, 0.2, config) == 0.0
    assert combine_unit_exposure("obfuscate", 0.35, 0.15, 0.75, 0, config) == combine_unit_exposure(
        "obfuscate", 0.35, 0.15, 0.75, 1.0, config
    )
    assert 0 < combine_unit_exposure("obfuscate", 0.35, 0.15, 0.75, 0, config) < 1
    assert combine_unit_exposure("obfuscate", 1, 1, 1, 0, config) == 1.0


def test_config_validation_rejects_invalid_weights():
    config = FastTIEConfig(alpha_visibility=0.5)
    try:
        config.validate()
    except ValueError as exc:
        assert "alpha weights" in str(exc)
    else:
        raise AssertionError("invalid Fast-TIE alpha weights were accepted")


def test_entity_total_aggregation_is_implemented_and_reported():
    unit = _unit("I1", "symptom", 0.8, 0.5, "cough")
    allocated = [_allocated(unit, "retain", "cough", "raw_content", True)]
    result = _estimate(FastTIEEstimator(FastTIEConfig(exposure_aggregation_level="entity")), [unit], allocated)
    assert "entity_total_aggregation_not_implemented_using_mention" not in result.warnings
    assert result.metadata["requested_exposure_aggregation_level"] == "entity"
    assert result.metadata["exposure_aggregation_level"] == "entity"
    assert result.metadata["entity_total_aggregation_implemented"] is True
    assert len(result.entity_exposures) == 1


def test_fast_tie_orders_all_retain_above_bootstrap_and_all_local():
    units = [
        _unit("I1", "person_name", 0.95, 0.01, "John Smith"),
        _unit("I2", "age", 0.45, 0.45, "65-year-old"),
        _unit("I3", "symptom", 0.85, 0.75, "cough"),
    ]
    estimator = FastTIEEstimator(semantic_backend=FakeSimilarityBackend())
    all_local = [_allocated(unit, "local") for unit in units]
    bootstrap = [
        _allocated(units[0], "local"),
        _allocated(units[1], "obfuscate", "older adult", "age_bucket"),
        _allocated(units[2], "retain", "cough", "raw_content", True),
    ]
    all_retain = [_allocated(unit, "retain", unit["raw_content"], "raw_content", True) for unit in units]
    local_result = _estimate(estimator, units, all_local)
    bootstrap_result = _estimate(estimator, units, bootstrap)
    retain_result = _estimate(estimator, units, all_retain)
    assert retain_result.total_exposure > bootstrap_result.total_exposure
    assert retain_result.total_exposure > local_result.total_exposure
    assert math.isclose(retain_result.sensitivity_weighted_exposure, 1.0)
    for result in (local_result, bootstrap_result, retain_result):
        assert result.estimator == "fast_tie_v1"
        assert result.estimator_type == "lightweight_task_aware_exposure_surrogate"
        assert 0.0 <= result.total_exposure <= 1.0
        assert math.isfinite(result.total_exposure)
        json.dumps(result.to_dict())


def test_fast_tie_reuses_static_features_without_changing_result():
    units = [
        _unit("I1", "person_name", 0.95, 0.01, "John Smith"),
        _unit("I2", "symptom", 0.85, 0.75, "cough"),
    ]
    allocated = [
        _allocated(units[0], "local"),
        _allocated(units[1], "retain", "cough", "raw_content", True),
    ]
    estimator = FastTIEEstimator(semantic_backend=FakeSimilarityBackend())
    first = _estimate(estimator, units, allocated)
    second = _estimate(estimator, units, allocated)

    assert first.to_dict() == second.to_dict()
    diagnostics = estimator.diagnostics()
    assert diagnostics["static_context_cache_hits"] >= 1
    assert diagnostics["semantic_feature_cache_hits"] >= 2


def test_current_medical_bootstrap_unit_features_and_candidate_precompute():
    task = {"task_type": "medical_diagnosis", "domain": "medical", "instruction": "What is the likely diagnosis?"}
    units = [
        _unit("I1", "person_name", 0.95, 0.01, "John Smith"),
        _unit("I2", "age", 0.45, 0.45, "65-year-old"),
        _unit("I3", "gender", 0.35, 0.20, "man"),
        _unit("I4", "negated_medical_history", 0.60, 0.50, "no history of pneumonia"),
        _unit("I5", "symptom", 0.85, 0.75, "cough"),
        _unit("I6", "symptom", 0.85, 0.75, "fever"),
        _unit("I7", "task_goal", 0.10, 0.71, "What is the likely diagnosis?"),
    ]
    candidates = ActionCandidateGenerator().generate(units, task)
    allocation = build_policy_from_rule(BootstrapPolicyWrapper(), task, units, candidates)
    artifact = CloudRequestBuilder().build(
        task=task, allocated_units=allocation.allocated_units,
    )
    observation = CloudObservation.from_request_artifact(
        task=task, artifact=artifact, allocated_units=allocation.allocated_units,
    )
    request = artifact.request_text
    estimator = FastTIEEstimator(semantic_backend=FakeSimilarityBackend())
    result = estimator.estimate(
        task, units, allocation, observation, request,
        emission_manifest=artifact.emission_manifest,
    )
    by_id = {unit.unit_id: unit for unit in result.unit_exposures}
    assert by_id["I1"].direct_visibility == 0.0
    assert by_id["I2"].direct_visibility == 0.35
    assert by_id["I2"].recoverability == 0.15
    assert by_id["I2"].semantic_preservation > 0.0
    assert by_id["I4"].direct_visibility == 1.0
    assert by_id["I4"].recoverability == 1.0
    assert by_id["I4"].semantic_preservation == 1.0
    assert by_id["I5"].learnable_exposure == 1.0
    assert by_id["I6"].learnable_exposure == 1.0
    precomputed = estimator.precompute_candidate_features(units, candidates)
    assert precomputed["I2"]["obfuscate"]["direct_visibility"] == 0.35
    assert precomputed["I2"]["obfuscate"]["recoverability"] == 0.15


def test_lower_dependency_creates_more_avoidable_exposure():
    units = [
        _unit("I1", "symptom", 0.8, 0.1, "cough"),
        _unit("I2", "symptom", 0.8, 0.9, "fever"),
    ]
    allocated = [_allocated(unit, "retain", unit["raw_content"], "raw_content", True) for unit in units]
    result = _estimate(FastTIEEstimator(semantic_backend=FakeSimilarityBackend()), units, allocated)
    by_id = {unit.unit_id: unit for unit in result.unit_exposures}
    assert by_id["I1"].avoidable_exposure > by_id["I2"].avoidable_exposure


def test_missing_unit_fields_fall_back_with_serialized_warnings():
    estimator = FastTIEEstimator(semantic_backend=FakeSimilarityBackend())
    result = estimator.estimate(
        task={"task_type": "medical_diagnosis"},
        information_units=[{"id": "I1", "semantic_category": "symptom"}],
        allocation_policy={"allocated_units": []},
        cloud_observation={"visible_information_units": []},
        minimal_cloud_request="Task type: medical_diagnosis",
    )
    assert "missing_allocated_unit:I1" in result.warnings
    assert "missing_raw_content:I1" in result.warnings
    assert "missing_privacy_risk:I1" in result.warnings
    assert "missing_task_dependency:I1" in result.warnings
    assert result.unit_exposures[0].privacy_risk == 0.5
    assert result.unit_exposures[0].task_dependency == 0.5
    json.dumps(result.to_dict())
