import math

from te_msi.exposure.aggregation import aggregate_risk_weighted_exposure
from te_msi.exposure.entity_direct import aggregate_entity_exposure


def test_shared_weighted_aggregation_matches_paper_formula():
    records = [
        {"privacy_risk": 0.8, "task_dependency": 0.2, "learnable_exposure": 0.5},
        {"privacy_risk": 0.6, "task_dependency": 0.4, "learnable_exposure": 0.25},
    ]
    result = aggregate_risk_weighted_exposure(records, epsilon=1e-8)
    assert math.isclose(result["sensitivity_weighted_exposure"], (0.8 * 0.5 + 0.6 * 0.25) / 1.4)
    assert math.isclose(
        result["avoidable_exposure"],
        (0.8 * 0.8 * 0.5 + 0.6 * 0.6 * 0.25) / (0.8 * 0.8 + 0.6 * 0.6),
    )


def test_entity_aggregation_prevents_repeated_mentions_from_changing_mass():
    mentions = [
        {
            "unit_id": "I1", "mention_id": "I1", "entity_group_id": "E1",
            "semantic_category": "age", "action": "abstract",
            "privacy_risk": 0.8, "task_dependency": 0.2,
            "direct_visibility": 0.2, "recoverability": 0.3,
            "semantic_preservation": 0.5, "indirect_inference": 0.0,
            "learnable_exposure": 0.5,
        },
        {
            "unit_id": "I2", "mention_id": "I2", "entity_group_id": "E1",
            "semantic_category": "age", "action": "local",
            "privacy_risk": 0.6, "task_dependency": 0.8,
            "direct_visibility": 0.0, "recoverability": 0.1,
            "semantic_preservation": 0.0, "indirect_inference": 0.0,
            "learnable_exposure": 0.1,
        },
    ]
    entities = aggregate_entity_exposure(mentions)
    result = aggregate_risk_weighted_exposure(
        entities,
        epsilon=1e-8,
        risk_key="entity_privacy_risk",
        dependency_key="entity_task_dependency",
        exposure_key="entity_learnable_exposure",
    )
    assert len(entities) == 1
    assert result["sensitivity_risk_mass"] == 0.8
    assert math.isclose(result["avoidable_risk_mass"], 0.8 * 0.2)
    assert result["sensitivity_weighted_exposure"] == 0.5
    assert result["avoidable_exposure"] == 0.5
