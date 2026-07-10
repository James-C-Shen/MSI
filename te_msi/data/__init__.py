from te_msi.data.pri_ddxplus_nlice import (
    augment_with_synthetic_identity,
    iter_json_records,
    normalize_pri_nlice_record,
    prepare_benchmark_samples,
)

__all__ = [
    "DatasetRecord",
    "DependencyDataset",
    "collate_fn",
    "augment_with_synthetic_identity",
    "iter_json_records",
    "normalize_pri_nlice_record",
    "prepare_benchmark_samples",
]


def __getattr__(name):
    if name in {"DatasetRecord", "DependencyDataset", "collate_fn"}:
        from te_msi.data import dataset

        return getattr(dataset, name)
    raise AttributeError(name)
