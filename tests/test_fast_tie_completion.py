from __future__ import annotations

import math

import pytest

from te_msi.allocation.schemas import AllocationPolicy, AllocatedInformationUnit, CloudObservation
from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.fast_tie import FastTIEEstimator
from te_msi.exposure.joint_exposure import estimate_joint_exposure, joint_template_metadata
from te_msi.exposure.semantic_preservation import SemanticBackendUnavailableError, estimate_semantic_preservation
from te_msi.exposure.schemas import UnitExposureFeatures
from te_msi.pipeline.request_builder import CloudRequestBuilder


class FakeBackend:
    def similarity(self, text_a: str, text_b: str) -> float:
        return 0.80 if (text_a, text_b) == ("65", "older adult") else 0.50


def _source(uid: str, category: str, raw: str, risk: float, dependency: float) -> dict:
    return {
        "id": uid,
        "mention_id": uid,
        "semantic_category": category,
        "raw_content": raw,
        "privacy_risk": risk,
        "task_dependency": dependency,
    }


def _allocated(source: dict, action: str, transformed: str | None = None, group: str | None = None) -> AllocatedInformationUnit:
    if action == "retain":
        transformed = source["raw_content"]
    return AllocatedInformationUnit(
        unit_id=source["id"],
        mention_id=source["mention_id"],
        entity_group_id=group or source.get("entity_group_id"),
        raw_content=source["raw_content"],
        semantic_category=source["semantic_category"],
        privacy_risk=source["privacy_risk"],
        task_dependency=source["task_dependency"],
        action=action,
        transformed_content=transformed,
        visible_to_cloud=action != "local",
        metadata={"transform": {"strategy": "raw_content" if action == "retain" else "age_bucket"}},
    )


def _estimate(units: list[dict], allocated: list[AllocatedInformationUnit], config: FastTIEConfig, *, strict_validation: bool = True) -> object:
    task = {"domain": "medical", "task_type": "medical_diagnosis"}
    policy = AllocationPolicy(name="test", allocated_units=allocated)
    artifact = CloudRequestBuilder().build(
        task=task, allocated_units=allocated, strict_validation=strict_validation
    )
    observation = CloudObservation.from_request_artifact(
        task=task, artifact=artifact, allocated_units=allocated
    )
    return FastTIEEstimator(config, semantic_backend=FakeBackend()).estimate(
        task=task,
        information_units=units,
        allocation_policy=policy,
        cloud_observation=observation,
        minimal_cloud_request=artifact.request_text,
        emission_manifest=artifact.emission_manifest,
    )


def test_request_aware_residual_and_same_entity_local_leak_are_explicit():
    local = _source("I1", "person_name", "Alice", 0.9, 0.1)
    retained = _source("I2", "person_name", "Alice", 0.9, 0.1)
    local["entity_group_id"] = retained["entity_group_id"] = "E_alice"
    config = FastTIEConfig(
        recoverability_mode="request_aware_v2",
        recoverability_total_component="residual_over_direct",
        local_exposure_mode="boundary_aware",
        enable_semantic_embeddings=False,
        exposure_aggregation_level="entity",
    )
    result = _estimate(
        [local, retained],
        [_allocated(local, "local", group="E_alice"), _allocated(retained, "retain", group="E_alice")],
        config,
        strict_validation=False,
    )
    by_id = {unit.unit_id: unit for unit in result.unit_exposures}
    assert by_id["I1"].observation_recoverability == 1.0
    assert by_id["I1"].direct_visibility == 1.0
    assert by_id["I1"].recoverability == 0.0
    assert by_id["I1"].recoverability_component_used == "residual_over_direct"
    assert by_id["I1"].recoverability_metadata["same_entity_visible_elsewhere"] is True
    assert result.metadata["recoverability_component_used"] == "residual_over_direct"
    assert result.metadata["exposure_aggregation_level"] == "entity"


def test_candidate_precompute_does_not_fabricate_observation_probability():
    config = FastTIEConfig(
        recoverability_mode="request_aware_v2",
        recoverability_total_component="residual_over_direct",
        enable_semantic_embeddings=False,
    )
    source = _source("I1", "age", "65", 0.4, 0.4)
    precomputed = FastTIEEstimator(config).precompute_candidate_features(
        [source],
        {"I1": [{"action": "obfuscate", "transformed_content": "older adult", "visible_to_cloud": True, "metadata": {"transform": {"strategy": "age_bucket"}}}]},
    )
    value = precomputed["I1"]["obfuscate"]
    assert value["observation_recoverability"] is None
    assert value["metadata"]["recoverability"]["mode"] == "candidate_precompute"
    assert value["recoverability_component_used"] == "residual_over_direct_fallback_legacy_proxy"


def test_strict_request_aware_mode_rejects_missing_manifest():
    config = FastTIEConfig(
        recoverability_mode="request_aware_v2",
        recoverability_total_component="residual_over_direct",
        strict_request_aware_recoverability=True,
        enable_semantic_embeddings=False,
    )
    source = _source("I1", "medication", "aspirin", 0.8, 0.5)
    allocated = [_allocated(source, "retain")]
    policy = AllocationPolicy(name="strict", allocated_units=allocated)
    with pytest.raises(ValueError, match="emission_manifest"):
        FastTIEEstimator(config).estimate(
            {"domain": "medical", "task_type": "medical_diagnosis"},
            [source], policy, {"visible_information_units": []}, "aspirin", emission_manifest=None,
        )


def test_strict_request_aware_mode_rejects_missing_final_request():
    config = FastTIEConfig(
        recoverability_mode="request_aware_v2",
        recoverability_total_component="residual_over_direct",
        strict_request_aware_recoverability=True,
        enable_semantic_embeddings=False,
    )
    source = _source("I1", "medication", "aspirin", 0.8, 0.5)
    allocated = [_allocated(source, "retain")]
    with pytest.raises(ValueError, match="final minimal_cloud_request"):
        FastTIEEstimator(config).estimate(
            {"domain": "medical", "task_type": "medical_diagnosis"},
            [source], AllocationPolicy(name="strict", allocated_units=allocated),
            {"visible_information_units": []}, None, emission_manifest=[],
        )


def test_real_backend_score_formula_is_preserved_with_fake_backend():
    config = FastTIEConfig(enable_semantic_embeddings=True)
    from te_msi.exposure.semantic_preservation import estimate_semantic_preservation

    score, metadata = estimate_semantic_preservation(
        {"raw_content": "65"},
        {"action": "obfuscate", "visible_to_cloud": True, "transformed_content": "older adult", "metadata": {"transform": {"strategy": "age_bucket"}}},
        FakeBackend(),
        config,
    )
    assert math.isclose(score, 0.70 * 0.80 + 0.30 * 0.75)
    assert metadata["backend_used"] is True


def test_entity_aggregation_uses_max_and_avoidable_risk_mass():
    high_dependency = _source("I1", "symptom", "fever", 0.9, 1.0)
    low_dependency = _source("I2", "symptom", "cough", 0.9, 0.0)
    result = _estimate(
        [high_dependency, low_dependency],
        [_allocated(high_dependency, "retain"), _allocated(low_dependency, "retain")],
        FastTIEConfig(enable_semantic_embeddings=False, exposure_aggregation_level="entity"),
    )
    assert result.metadata["avoidable_risk_mass"] == pytest.approx(0.9)
    assert result.avoidable_exposure == pytest.approx(1.0)
    assert result.metadata["entity_count"] == 2
    assert result.metadata["mention_entity_component_delta"]["avoidable_exposure"] == pytest.approx(0.0)


def test_mention_avoidable_denominator_excludes_high_dependency_risk_mass():
    high_dependency = _source("I1", "symptom", "fever", 0.9, 1.0)
    low_dependency = _source("I2", "symptom", "cough", 0.9, 0.0)
    result = _estimate(
        [high_dependency, low_dependency],
        [_allocated(high_dependency, "retain"), _allocated(low_dependency, "retain")],
        FastTIEConfig(enable_semantic_embeddings=False, exposure_aggregation_level="mention"),
    )
    assert result.metadata["avoidable_risk_mass"] == pytest.approx(0.9)
    assert result.avoidable_exposure == pytest.approx(1.0)


def test_avoidable_exposure_is_zero_when_no_risk_is_avoidable():
    unit = _source("I1", "symptom", "fever", 0.9, 1.0)
    result = _estimate(
        [unit], [_allocated(unit, "retain")],
        FastTIEConfig(enable_semantic_embeddings=False, exposure_aggregation_level="entity"),
    )
    assert result.metadata["avoidable_risk_mass"] == pytest.approx(0.0)
    assert result.avoidable_exposure == pytest.approx(0.0)


def test_joint_entity_inputs_do_not_reuse_one_entity_for_multiple_slots():
    feature = UnitExposureFeatures(
        unit_id="I1", mention_id="I1", entity_group_id="E1", semantic_category="person_name",
        action="retain", privacy_risk=0.8, task_dependency=0.2, raw_content="Alice",
        transformed_content="Alice", visible_to_cloud=True, direct_visibility=1.0,
        recoverability=0.0, semantic_preservation=1.0, indirect_inference=0.0,
        learnable_exposure=1.0, sensitive_exposure=0.8, avoidable_exposure=0.8,
    )
    entities = [{
        "entity_group_id": "E1", "representative_mention_id": "I1",
        "semantic_category": "person_name", "entity_learnable_exposure": 1.0,
    }]
    _, records = estimate_joint_exposure(
        [feature], "general", entity_exposures=entities, aggregation_level="entity"
    )
    direct = next(record for record in records if record.template_name == "direct_identifier_sensitive_attribute")
    assert direct.activated is False


@pytest.mark.parametrize(
    ("domain", "categories", "template"),
    [
        ("medical", ["person_name", "diagnosis"], "direct_identity_condition"),
        ("travel", ["person_name", "destination", "travel_date"], "identity_destination_date"),
        ("legal", ["legal_party", "fact_pattern"], "identity_legal_matter"),
        ("legal", ["legal_party", "case_citation"], "party_case_citation_linkage"),
        ("finance", ["person_name", "account_number", "debt"], "identity_account_financial_status"),
        ("unknown", ["person_name", "diagnosis"], "direct_identifier_sensitive_attribute"),
    ],
)
def test_joint_template_registry_activates_the_expected_domain_template(domain, categories, template):
    features = [
        UnitExposureFeatures(
            unit_id=f"I{index}", mention_id=f"I{index}", entity_group_id=f"E{index}",
            semantic_category=category, action="retain", privacy_risk=0.8, task_dependency=0.2,
            raw_content=category, transformed_content=category, visible_to_cloud=True,
            direct_visibility=1.0, recoverability=0.0, semantic_preservation=1.0,
            indirect_inference=0.0, learnable_exposure=1.0, sensitive_exposure=0.8,
            avoidable_exposure=0.64,
        )
        for index, category in enumerate(categories, start=1)
    ]
    score, records = estimate_joint_exposure(features, domain)
    assert score > 0.0
    assert next(record for record in records if record.template_name == template).activated


def test_unknown_domain_uses_general_metadata_not_medical_templates():
    metadata = joint_template_metadata("unknown", "open_qa")
    assert metadata["resolved_template_domain"] == "general"
    assert "direct_identity_condition" not in metadata["template_names"]


def test_semantic_strict_failure_is_not_silently_replaced_by_prior():
    class FailingBackend:
        def similarity(self, text_a, text_b):
            raise RuntimeError("embedding unavailable")

    config = FastTIEConfig(strict_real_semantic_backend=True)
    with pytest.raises(RuntimeError, match="embedding unavailable"):
        estimate_semantic_preservation(
            {"raw_content": "65"},
            {"action": "obfuscate", "visible_to_cloud": True, "transformed_content": "older adult"},
            FailingBackend(), config,
        )
