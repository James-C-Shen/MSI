from te_msi.exposure.entity_direct import aggregate_entity_direct_exposure, compare_mention_entity_exposure


def _mention(unit_id, action, direct, group="E_med"):
    return {
        "unit_id": unit_id, "mention_id": unit_id, "entity_group_id": group,
        "semantic_category": "medication", "action": action,
        "direct_visibility": direct, "privacy_risk": 0.8, "task_dependency": 0.6,
    }


def test_entity_direct_uses_max_for_local_and_visible_duplicate() -> None:
    record = aggregate_entity_direct_exposure([_mention("I1", "local", 1.0), _mention("I7", "retain", 1.0)])[0]
    assert record["entity_direct_visibility"] == 1.0
    assert record["local_mention_ids"] == ["I1"]
    assert record["visible_mention_ids"] == ["I7"]
    assert record["exposure_reason"] == "visible_duplicate_mention"


def test_all_local_unexposed_entity_is_zero_and_max_is_not_mean_or_sum() -> None:
    assert aggregate_entity_direct_exposure([_mention("I1", "local", 0), _mention("I7", "local", 0)])[0]["entity_direct_visibility"] == 0
    record = aggregate_entity_direct_exposure([
        _mention("I1", "abstract", 0.2), _mention("I2", "abstract", 0.7), _mention("I3", "abstract", 0.4),
    ])[0]
    assert record["entity_direct_visibility"] == 0.7


def test_entity_comparison_reports_duplicate_overcount() -> None:
    summary = compare_mention_entity_exposure([_mention("I1", "local", 1), _mention("I7", "retain", 1)])
    assert summary["mention_count"] == 2
    assert summary["entity_count"] == 1
    assert summary["duplicate_entity_count"] == 1
    assert summary["repeated_mention_ratio"] == 0.5
    assert summary["repeated_entity_overcount_ratio"] == 0.5
    assert summary["mention_entity_direct_delta"] == 0.0
