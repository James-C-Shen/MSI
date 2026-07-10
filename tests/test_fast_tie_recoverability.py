from te_msi.exposure.recoverability import estimate_fast_recoverability


def _allocated(action, transformed=None, strategy="", visible=True, preserves_exact=False):
    return {
        "action": action,
        "transformed_content": transformed,
        "visible_to_cloud": visible,
        "metadata": {
            "transform": {
                "strategy": strategy,
                "preserves_exact_value": preserves_exact,
            }
        },
    }


def test_recoverability_rules_and_priors():
    unit = {"raw_content": "65-year-old"}
    assert estimate_fast_recoverability(unit, _allocated("local", visible=False))[0] == 0.0
    assert estimate_fast_recoverability(unit, _allocated("retain", "65-year-old"))[0] == 1.0
    assert estimate_fast_recoverability(unit, _allocated("obfuscate", "older adult", "age_bucket"))[0] == 0.15
    assert estimate_fast_recoverability(unit, _allocated("obfuscate", "[masked]", "masked_identifier"))[0] == 0.02


def test_exact_preserving_obfuscation_is_fully_recoverable():
    score, metadata = estimate_fast_recoverability(
        {"raw_content": "no history of pneumonia"},
        _allocated(
            "obfuscate",
            "no history of pneumonia",
            "preserve_negated_phrase_for_safety",
            preserves_exact=True,
        ),
    )
    assert score == 1.0
    assert metadata["reason"] == "transform_preserves_exact_value"
