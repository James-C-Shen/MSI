from te_msi.parser.merger import InformationUnitMergerValidator
from te_msi.schemas import InformationUnit


def _unit(
    category: str,
    source: str,
    *,
    score: float | None = None,
    text: str = "HSBC",
) -> InformationUnit:
    metadata = {"source": source}
    if score is not None:
        metadata["gliner_score"] = score
    return InformationUnit(
        uid="tmp", text=text, category=category,
        start=0, end=len(text), metadata=metadata,
    )


def test_same_span_prefers_specific_organization_over_generic_location() -> None:
    merger = InformationUnitMergerValidator()

    units = merger.merge(
        "HSBC",
        [_unit("location", "generic_regex")],
        [_unit("organization", "gliner", score=0.93)],
        [],
    )

    assert len(units) == 1
    assert units[0].semantic_category == "organization"
    assert units[0].metadata["same_span_resolution"][0]["discarded_category"] == "location"


def test_same_span_prefers_deterministic_travel_date_over_generic_date() -> None:
    merger = InformationUnitMergerValidator()

    units = merger.merge(
        "Friday",
        [_unit("travel_date", "regex")],
        [_unit("date", "gliner", score=0.99)],
        [],
    )

    assert len(units) == 1
    assert units[0].semantic_category == "travel_date"


def test_hospital_only_wins_when_text_has_medical_institution_evidence() -> None:
    merger = InformationUnitMergerValidator()

    court = merger.merge(
        "Veterans Court",
        [_unit("organization", "generic_regex", text="Veterans Court")],
        [_unit("hospital", "gliner", score=0.95, text="Veterans Court")],
        [],
    )
    hospital = merger.merge(
        "Theme Hospital",
        [_unit("organization", "generic_regex", text="Theme Hospital")],
        [_unit("hospital", "gliner", score=0.95, text="Theme Hospital")],
        [],
    )

    assert court[0].semantic_category == "organization"
    assert hospital[0].semantic_category == "hospital"
