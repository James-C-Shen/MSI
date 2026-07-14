from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from tests.recoverability_gbt_test_helpers import metadata, prediction_row, synthetic_rows


def test_batch_api_matches_single_predictions():
    rows = synthetic_rows()
    estimator = GBTRecoverabilityEstimator.fit(rows, metadata=metadata())
    inputs = [prediction_row(row) for row in rows[:5]]
    batch = estimator.predict_batch(inputs)
    singles = [estimator.predict(**row) for row in inputs]
    assert [row.to_dict() for row in batch] == [row.to_dict() for row in singles]
