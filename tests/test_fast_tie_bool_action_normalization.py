from enum import Enum

import pytest

from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.direct_visibility import normalize_action, parse_bool
from te_msi.exposure.fast_tie import FastTIEEstimator


class Action(Enum):
    LOCAL = "local"


@pytest.mark.parametrize("value", [False, "false", "False", "0", "no", None])
def test_false_like_values_never_become_true(value):
    assert parse_bool(value) is False


def test_action_enum_and_qualified_name_normalize():
    assert normalize_action(Action.LOCAL) == "local"
    assert normalize_action("Action.LOCAL") == "local"


def test_candidate_precompute_does_not_coerce_unknown_to_local():
    estimator = FastTIEEstimator(FastTIEConfig(enable_semantic_embeddings=False))
    result = estimator.precompute_candidate_features(
        [{"id": "I1", "raw_content": "secret", "semantic_category": "medication"}],
        {"I1": [{"action": "mystery", "visible_to_cloud": "false"}]},
    )
    assert "unknown" in result["I1"]
    direct = result["I1"]["unknown"]["metadata"]["direct_visibility"]
    assert direct["action"] == "unknown"
    assert direct["reason"] == "unknown_action_conservative_fallback"


def test_unknown_action_raises_in_strict_mode():
    estimator = FastTIEEstimator(FastTIEConfig(
        enable_semantic_embeddings=False,
        recoverability_unknown_strategy_policy="error",
    ))
    with pytest.raises(ValueError, match="unknown_action"):
        estimator.precompute_candidate_features(
            [{"id": "I1", "raw_content": "secret", "semantic_category": "medication"}],
            {"I1": [{"action": "mystery"}]},
        )
