from te_msi.audit.recoverability_gbt_split import (
    EXPECTED_DATASETS,
    PARTITIONS,
    build_primary_split,
    partition_for_sample,
    validate_primary_split,
)


def _rows():
    return [
        {"dataset": dataset, "sample_id": f"{dataset}_{index}", "policy_name": policy}
        for dataset in EXPECTED_DATASETS
        for index in range(12)
        for policy in ("all_retain", "privacy_first")
    ]


def test_primary_split_is_stable_stratified_and_sample_disjoint():
    first = build_primary_split(_rows(), seed="fixed")
    second = build_primary_split(reversed(_rows()), seed="fixed")
    assert first == second
    validation = validate_primary_split(first)
    assert validation["valid"], validation["failures"]
    for dataset in EXPECTED_DATASETS:
        for partition in PARTITIONS:
            assert first["per_dataset_counts"][dataset][partition] > 0
    for row in _rows():
        assert partition_for_sample(first, row["sample_id"]) in PARTITIONS


def test_primary_split_keeps_all_policies_for_sample_together():
    artifact = build_primary_split(_rows(), seed="fixed")
    assignments = {}
    for row in _rows():
        assignments.setdefault(row["sample_id"], set()).add(partition_for_sample(artifact, row["sample_id"]))
    assert all(len(values) == 1 for values in assignments.values())
