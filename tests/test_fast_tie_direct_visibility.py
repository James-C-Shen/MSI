from te_msi.exposure.direct_visibility import estimate_direct_visibility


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


def test_direct_visibility_rule_priority_and_priors():
    unit = {"raw_content": "65-year-old"}
    assert estimate_direct_visibility(unit, _allocated("local", visible=False))[0] == 0.0
    assert estimate_direct_visibility(unit, _allocated("retain", "65-year-old"))[0] == 1.0
    assert estimate_direct_visibility(unit, _allocated("obfuscate", "older adult", "age_bucket"))[0] == 0.35
    assert estimate_direct_visibility(unit, _allocated("obfuscate", "[masked]", "masked_identifier"))[0] == 0.05
    assert estimate_direct_visibility(unit, _allocated("obfuscate", "65-year-old", "generic_obfuscate"))[0] == 1.0
    assert estimate_direct_visibility(unit, _allocated("obfuscate", "patient: 65-year-old", "generic_obfuscate"))[0] >= 0.85


def test_exact_preserving_transform_has_full_direct_visibility():
    unit = {"raw_content": "no history of pneumonia"}
    score, metadata = estimate_direct_visibility(
        unit,
        _allocated(
            "obfuscate",
            "no history of pneumonia",
            "preserve_negated_phrase_for_safety",
            preserves_exact=True,
        ),
    )
    assert score == 1.0
    assert metadata["reason"] == "transform_preserves_exact_value"
