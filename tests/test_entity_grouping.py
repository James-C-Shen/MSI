from te_msi.parser.entity_grouping import assign_entity_groups, expand_repeated_mentions


def _unit(unit_id, raw, category, span):
    return {"id": unit_id, "raw_content": raw, "semantic_category": category, "span": span, "metadata": {}}


def test_equal_value_and_category_at_different_spans_share_entity() -> None:
    units = [_unit("I1", "aspirin", "medication", [0, 7]), _unit("I7", "Aspirin", "drug", [20, 27])]
    assign_entity_groups(units, domain="medical")
    assert units[0]["entity_group_id"] == units[1]["entity_group_id"]
    assert [unit["mention_id"] for unit in units] == ["I1", "I7"]
    assert units[0]["metadata"]["entity_grouping"]["mention_count"] == 2


def test_same_text_different_category_does_not_group() -> None:
    units = [_unit("I1", "aspirin", "medication", [0, 7]), _unit("I2", "aspirin", "diagnosis", [20, 27])]
    assign_entity_groups(units)
    assert units[0]["entity_group_id"] != units[1]["entity_group_id"]


def test_entity_ids_are_stable_across_order_and_missing_legacy_fields() -> None:
    first = [_unit("I1", "aspirin", "medication", [0, 7]), _unit("I2", "cough", "symptom", [8, 13])]
    second = list(reversed([dict(unit, metadata={}) for unit in first]))
    assign_entity_groups(first)
    assign_entity_groups(second)
    assert {unit["id"]: unit["entity_group_id"] for unit in first} == {unit["id"]: unit["entity_group_id"] for unit in second}


def test_ambiguous_category_word_is_not_grouped_across_mentions() -> None:
    units = [_unit("I1", "hospital", "hospital", [0, 8]), _unit("I2", "hospital", "hospital", [20, 28])]
    assign_entity_groups(units)
    assert units[0]["entity_group_id"] != units[1]["entity_group_id"]


def test_repeated_source_occurrences_are_materialized_before_grouping() -> None:
    units = [_unit("I1", "forest", "location", [0, 6])]
    expanded = expand_repeated_mentions(units, "forest then forest")
    assign_entity_groups(expanded)
    assert len(expanded) == 2
    assert expanded[1]["id"] == "I1_M2"
    assert expanded[0]["entity_group_id"] == expanded[1]["entity_group_id"]


def test_repeated_expansion_does_not_create_mentions_inside_existing_units() -> None:
    units = [
        _unit("I1", "University of Munich", "organization", [10, 30]),
        _unit("I2", "Technical University", "organization", [0, 20]),
    ]

    expanded = expand_repeated_mentions(
        units,
        "Technical University of Munich",
    )

    assert [unit["span"] for unit in expanded if unit["raw_content"] == "University of Munich"] == [
        [10, 30]
    ]


def test_repeated_expansion_skips_surface_forms_with_multiple_categories() -> None:
    units = [
        _unit("I1", "Island", "location", [0, 6]),
        _unit("I2", "Island", "attraction_preference", [20, 26]),
    ]

    expanded = expand_repeated_mentions(units, "Island then Island then Island")

    assert len(expanded) == 2
