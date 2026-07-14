from te_msi.parser.overlap_resolution import assign_overlap_components, classify_overlap, suppress_structural_overlap_parents


def _unit(unit_id, span, text, category):
    return {"id": unit_id, "span": span, "raw_content": text, "semantic_category": category, "metadata": {}}


def test_overlap_kinds_and_components() -> None:
    exact_a = _unit("I1", [0, 4], "pain", "symptom")
    exact_b = _unit("I2", [0, 4], "pain", "clinical_symptom")
    conflict = _unit("I3", [0, 4], "pain", "diagnosis")
    nested = _unit("I4", [1, 3], "ai", "symptom")
    crossing = _unit("I5", [3, 7], "next", "constraint")
    disjoint = _unit("I6", [8, 9], "z", "age")
    assert classify_overlap(exact_a, exact_b) == "exact_duplicate"
    assert classify_overlap(exact_a, conflict) == "same_span_category_conflict"
    assert classify_overlap(exact_a, nested) == "nested"
    assert classify_overlap(exact_a, crossing) == "crossing"
    assert classify_overlap(exact_a, disjoint) == "disjoint"
    summary = assign_overlap_components([exact_a, exact_b, conflict, nested, crossing, disjoint])
    assert summary["pair_counts"]["crossing"] >= 1
    assert exact_a["metadata"]["overlap_resolution"]["overlap_component_id"] == "O1"


def test_structural_parent_is_suppressed_before_policy_but_child_remains() -> None:
    parent = _unit("I1", [0, 20], "What medication?", "task_goal")
    child = _unit("I2", [5, 15], "medication", "medication")
    active, suppressed = suppress_structural_overlap_parents([parent, child])
    assert [unit["id"] for unit in active] == ["I2"]
    assert suppressed == [{
        "unit_id": "I1", "reason": "structural_parent_contains_precise_mentions",
        "child_unit_ids": ["I2"], "semantic_category": "task_goal", "span": [0, 20],
    }]
