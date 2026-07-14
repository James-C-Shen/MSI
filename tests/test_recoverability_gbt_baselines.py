from te_msi.exposure.recoverability_gbt_baselines import fit_hierarchical_lookup, predict_hierarchical_lookup
from tests.recoverability_gbt_test_helpers import synthetic_rows


def test_hierarchical_lookup_uses_train_statistics_and_backoff():
    rows = synthetic_rows(40)
    artifact = fit_hierarchical_lookup(rows, min_support=100)
    prediction, key = predict_hierarchical_lookup(artifact, rows[0], "observation")
    assert 0 <= prediction <= 1
    assert key == "global"
