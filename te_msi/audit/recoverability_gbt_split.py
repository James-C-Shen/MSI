"""Dataset-stratified sample-disjoint splits for Recoverability GBT v1."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from te_msi.audit.utils import stable_hash


SPLIT_VERSION = "recoverability_gbt_primary_split_v1"
PARTITIONS = (
    "teacher_calibration",
    "student_train",
    "student_validation",
    "student_test",
)
DEFAULT_RATIOS = {
    "teacher_calibration": 0.20,
    "student_train": 0.45,
    "student_validation": 0.15,
    "student_test": 0.20,
}
EXPECTED_DATASETS = ("medqa", "casehold", "sharegpt", "wildchat")


def infer_dataset(row: dict[str, Any]) -> str:
    """Resolve one of the four benchmark datasets without inspecting raw text."""
    declared = str(row.get("dataset") or row.get("dataset_name") or "").strip().lower()
    aliases = {
        "medqa": "medqa",
        "casehold": "casehold",
        "case_hold": "casehold",
        "sharegpt": "sharegpt",
        "share_gpt": "sharegpt",
        "wildchat": "wildchat",
        "wild_chat": "wildchat",
    }
    if declared in aliases:
        return aliases[declared]
    sample_id = str(row.get("sample_id") or "").strip().lower()
    for dataset in EXPECTED_DATASETS:
        if sample_id.startswith(f"{dataset}_"):
            return dataset
    raise ValueError(f"Unable to infer benchmark dataset for sample_id={row.get('sample_id')!r}")


def _partition_counts(sample_count: int, ratios: dict[str, float]) -> dict[str, int]:
    if sample_count < len(PARTITIONS):
        raise ValueError(
            f"At least {len(PARTITIONS)} samples are required for a four-way split; got {sample_count}"
        )
    if set(ratios) != set(PARTITIONS):
        raise ValueError(f"Split ratios must define exactly {PARTITIONS}")
    total = sum(float(ratios[name]) for name in PARTITIONS)
    if abs(total - 1.0) > 1e-9 or any(float(ratios[name]) <= 0 for name in PARTITIONS):
        raise ValueError("Split ratios must be positive and sum to one")
    exact = {name: sample_count * float(ratios[name]) for name in PARTITIONS}
    counts = {name: max(1, int(exact[name])) for name in PARTITIONS}
    while sum(counts.values()) < sample_count:
        name = max(PARTITIONS, key=lambda key: (exact[key] - counts[key], -PARTITIONS.index(key)))
        counts[name] += 1
    while sum(counts.values()) > sample_count:
        candidates = [name for name in PARTITIONS if counts[name] > 1]
        if not candidates:
            raise ValueError("Unable to satisfy non-empty partition constraint")
        name = max(candidates, key=lambda key: (counts[key] - exact[key], PARTITIONS.index(key)))
        counts[name] -= 1
    return counts


def build_primary_split(
    rows: Iterable[dict[str, Any]],
    *,
    seed: str = "recoverability-gbt-v1",
    ratios: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build a stable four-way split while keeping every sample intact."""
    resolved_ratios = dict(ratios or DEFAULT_RATIOS)
    samples_by_dataset: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        sample_id = str(row.get("sample_id") or "").strip()
        if not sample_id:
            raise ValueError("Every split row requires a non-empty sample_id")
        samples_by_dataset[infer_dataset(row)].add(sample_id)
    missing = [dataset for dataset in EXPECTED_DATASETS if not samples_by_dataset.get(dataset)]
    if missing:
        raise ValueError(f"Primary split is missing datasets: {missing}")

    partition_ids = {name: [] for name in PARTITIONS}
    per_dataset_counts: dict[str, dict[str, int]] = {}
    dataset_hashes: dict[str, str] = {}
    for dataset in EXPECTED_DATASETS:
        sample_ids = sorted(samples_by_dataset[dataset])
        ordered = sorted(
            sample_ids,
            key=lambda sample_id: stable_hash({"seed": seed, "dataset": dataset, "sample_id": sample_id}),
        )
        counts = _partition_counts(len(ordered), resolved_ratios)
        cursor = 0
        per_dataset_counts[dataset] = {"total": len(ordered), **counts}
        dataset_hashes[dataset] = stable_hash({"dataset": dataset, "sample_ids": sample_ids})
        for partition in PARTITIONS:
            next_cursor = cursor + counts[partition]
            partition_ids[partition].extend(ordered[cursor:next_cursor])
            cursor = next_cursor
        if cursor != len(ordered):
            raise AssertionError("Internal split allocation error")

    artifact: dict[str, Any] = {
        "version": SPLIT_VERSION,
        "seed": str(seed),
        "ratios": {name: float(resolved_ratios[name]) for name in PARTITIONS},
        "dataset_hashes": dataset_hashes,
        "per_dataset_counts": per_dataset_counts,
        "sample_count": sum(len(samples_by_dataset[name]) for name in EXPECTED_DATASETS),
    }
    for partition in PARTITIONS:
        artifact[f"{partition}_sample_ids"] = sorted(partition_ids[partition])
    artifact["split_hash"] = stable_hash(artifact)
    validation = validate_primary_split(artifact)
    if not validation["valid"]:
        raise ValueError(f"Invalid primary split: {validation['failures']}")
    return artifact


def validate_primary_split(artifact: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    if artifact.get("version") != SPLIT_VERSION:
        failures.append("version_mismatch")
    partition_sets = {
        name: set(str(value) for value in artifact.get(f"{name}_sample_ids", []))
        for name in PARTITIONS
    }
    for index, left in enumerate(PARTITIONS):
        for right in PARTITIONS[index + 1 :]:
            if partition_sets[left] & partition_sets[right]:
                failures.append(f"sample_overlap:{left}:{right}")
    counts = artifact.get("per_dataset_counts") or {}
    for dataset in EXPECTED_DATASETS:
        dataset_counts = counts.get(dataset) or {}
        if int(dataset_counts.get("total", 0)) <= 0:
            failures.append(f"dataset_missing:{dataset}")
        for partition in PARTITIONS:
            expected = int(dataset_counts.get(partition, 0))
            actual = sum(sample_id.startswith(f"{dataset}_") for sample_id in partition_sets[partition])
            if expected <= 0:
                failures.append(f"empty_partition:{dataset}:{partition}")
            if expected != actual:
                failures.append(f"count_mismatch:{dataset}:{partition}:{expected}:{actual}")
    union = set().union(*partition_sets.values())
    if len(union) != int(artifact.get("sample_count", -1)):
        failures.append("sample_count_mismatch")
    expected_hash = stable_hash({key: value for key, value in artifact.items() if key != "split_hash"})
    if artifact.get("split_hash") != expected_hash:
        failures.append("split_hash_mismatch")
    return {
        "valid": not failures,
        "failures": failures,
        "sample_leakage_count": sum(value.startswith("sample_overlap") for value in failures),
        "partition_sample_counts": {name: len(values) for name, values in partition_sets.items()},
    }


def partition_for_sample(artifact: dict[str, Any], sample_id: str) -> str | None:
    matches = [
        name for name in PARTITIONS
        if str(sample_id) in set(artifact.get(f"{name}_sample_ids", []))
    ]
    if len(matches) > 1:
        raise ValueError(f"Sample {sample_id!r} appears in multiple partitions: {matches}")
    return matches[0] if matches else None
