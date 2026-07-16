from te_msi.parser.overlap_resolution import (
    annotate_nested_hierarchy,
    select_allocation_units,
)
from te_msi.parser.merger import InformationUnitMergerValidator
from te_msi.schemas import InformationUnit


def _unit(uid: str, text: str, category: str, start: int, end: int) -> InformationUnit:
    return InformationUnit(uid=uid, text=text, category=category, start=start, end=end)


def test_structural_parent_is_retained_for_audit_but_not_allocation() -> None:
    parent = _unit("I1", "Please summarize Alice's profile", "task_goal", 0, 32)
    child = _unit("I2", "Alice", "person_name", 17, 22)

    summary = annotate_nested_hierarchy([parent, child])

    assert summary["atomic_unit_count"] == 1
    assert parent.metadata["iu_hierarchy"]["child_unit_ids"] == ["I2"]
    assert parent.metadata["iu_hierarchy"]["allocation_eligible"] is False
    assert child.metadata["iu_hierarchy"]["parent_unit_ids"] == ["I1"]
    assert child.metadata["iu_hierarchy"]["allocation_eligible"] is True
    assert select_allocation_units([parent, child]) == [child]


def test_complete_composite_value_absorbs_nested_fragments() -> None:
    citation = _unit("I1", "Smith v. Jones, 123 F.3d 45", "case_citation", 0, 29)
    person = _unit("I2", "Smith", "person_name", 0, 5)

    annotate_nested_hierarchy([citation, person])

    assert citation.metadata["iu_hierarchy"]["allocation_eligible"] is True
    assert person.metadata["iu_hierarchy"]["allocation_eligible"] is False
    assert person.metadata["iu_hierarchy"]["suppressed_by_unit_id"] == "I1"


def test_hierarchy_records_only_direct_edges_and_all_ancestors() -> None:
    outer = _unit("I1", "abcdefghij", "prompt_context", 0, 10)
    middle = _unit("I2", "cdefgh", "case_citation", 2, 8)
    inner = _unit("I3", "de", "person_name", 3, 5)

    annotate_nested_hierarchy([outer, middle, inner])

    assert outer.metadata["iu_hierarchy"]["child_unit_ids"] == ["I2"]
    assert inner.metadata["iu_hierarchy"]["parent_unit_ids"] == ["I2"]
    assert inner.metadata["iu_hierarchy"]["ancestor_unit_ids"] == ["I1", "I2"]


def test_target_slot_and_precise_cities_are_not_swallowed_by_broad_parents() -> None:
    conclusion = _unit("I1", "The court held (<HOLDING>)", "court_conclusion", 0, 28)
    holding = _unit("I2", "<HOLDING>", "holding_slot", 16, 25)
    preference = _unit("I3", "Visit London and Paris", "preference", 30, 52)
    london = _unit("I4", "London", "city", 36, 42)
    paris = _unit("I5", "Paris", "city", 47, 52)

    annotate_nested_hierarchy([conclusion, holding, preference, london, paris])

    selected = {unit.uid for unit in select_allocation_units([conclusion, holding, preference, london, paris])}
    assert "I2" in selected
    assert {"I4", "I5"} <= selected
    assert "I1" not in selected
    assert "I3" not in selected


def test_merger_preserves_uncovered_parent_text_as_residual_atoms() -> None:
    prompt = "Visit London and Paris without sharing my account."
    parent = _unit("P", prompt, "preference", 0, len(prompt))
    london = _unit("L", "London", "city", 6, 12)
    paris = _unit("R", "Paris", "city", 17, 22)

    units = InformationUnitMergerValidator().merge(prompt, [parent, london, paris], [], [])
    selected = select_allocation_units(units)

    assert {"London", "Paris"} <= {unit.raw_content for unit in selected}
    residual_text = " ".join(
        unit.raw_content for unit in selected if unit.metadata.get("source") == "residual_atom"
    )
    assert "without sharing my account" in residual_text


def test_merger_drops_connector_only_residuals_but_keeps_negation() -> None:
    merger = InformationUnitMergerValidator()
    assert merger._is_meaningful_residual("and") is False
    assert merger._is_meaningful_residual("of the") is False
    assert merger._is_meaningful_residual("without") is True
    assert merger._is_meaningful_residual("only if") is True


def test_crossing_residual_constraint_wins_over_task_framing() -> None:
    framing = _unit("I1", ". Start", "task_goal", 40, 47)
    constraint = _unit("I2", "Start with an overview of the", "constraint", 42, 71)
    framing.metadata["source"] = "residual_atom"
    constraint.metadata["source"] = "residual_atom"

    annotate_nested_hierarchy([framing, constraint])

    assert framing.metadata["iu_hierarchy"]["allocation_eligible"] is False
    assert framing.metadata["iu_hierarchy"]["suppressed_by_unit_id"] == "I2"
    assert constraint.metadata["iu_hierarchy"]["allocation_eligible"] is True
