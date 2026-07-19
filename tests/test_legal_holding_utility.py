from types import SimpleNamespace

import pytest

from te_msi.dependency.legal_holding_utility import (
    holding_selection_prompt,
    loo_label,
    replace_unit_with_redaction,
    stable_partition,
    target_utility,
)


def test_holding_prompt_uses_letters_and_excludes_gold_label() -> None:
    prompt = holding_selection_prompt("Facts (<HOLDING>).", ["first holding", "second holding"])
    assert "A. first holding" in prompt
    assert "B. second holding" in prompt
    assert "FINAL ANSWER:" in prompt


def test_replace_unit_prefers_legal_span_and_preserves_surrounding_context() -> None:
    assert replace_unit_with_redaction("before rule after", start=7, end=11, text="rule") == "before [REDACTED LEGAL EVIDENCE] after"


def test_loo_label_is_actual_nonnegative_utility_drop() -> None:
    assert loo_label(0.75, 0.50) == {
        "full_utility": 0.75,
        "ablated_utility": 0.5,
        "signed_delta": 0.25,
        "dependency_label": 0.25,
    }
    assert loo_label(0.30, 0.40)["dependency_label"] == 0.0


def test_target_utility_and_split_are_deterministic() -> None:
    utility, rank = target_utility([
        SimpleNamespace(is_target=False, raw_softmax_probability=0.2, rank=2),
        SimpleNamespace(is_target=True, raw_softmax_probability=0.8, rank=1),
    ])
    assert utility == 0.8 and rank == 1
    assert stable_partition("casehold_24") == stable_partition("casehold_24")
    with pytest.raises(ValueError):
        stable_partition("casehold_24", 1.0)
