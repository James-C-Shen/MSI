from te_msi.audit.recovery_calibration import reliability_bins


def test_reliability_bins_have_support_and_bounds():
    bins = reliability_bins([0.1, 0.9], [False, True], bin_count=2)
    assert sum(item["support"] for item in bins) == 2
    assert all("lower_bound" in item and "upper_bound" in item and "absolute_gap" in item for item in bins)
