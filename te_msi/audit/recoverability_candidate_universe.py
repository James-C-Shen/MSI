"""PII-free candidate-universe metadata for online Recoverability features."""

from __future__ import annotations

from typing import Any

from te_msi.audit.recoverability_gbt_split import EXPECTED_DATASETS
from te_msi.audit.utils import stable_hash


UNIVERSE_VERSION = "recoverability_candidate_universe_v1"


def build_candidate_universe(
    pool: dict[str, Any],
    *,
    attacker_profile_id: str,
    configured_candidate_count: int,
    split_hash: str,
) -> dict[str, Any]:
    if configured_candidate_count <= 1:
        raise ValueError("configured_candidate_count must be greater than one")
    categories = pool.get("categories") or {}
    entries: dict[str, dict[str, Any]] = {}
    for dataset in EXPECTED_DATASETS:
        for category, values in sorted(categories.items()):
            available_values = len(values or [])
            available_decoys = max(0, available_values - 1)
            effective = min(configured_candidate_count, max(1, available_values))
            key = f"{dataset}|{category}|{attacker_profile_id}"
            entries[key] = {
                "dataset": dataset,
                "domain": "medical" if dataset in {"medqa", "casehold"} else "open_domain",
                "canonical_category": str(category),
                "attacker_profile_id": attacker_profile_id,
                "available_decoy_count": available_decoys,
                "available_pool_value_count": available_values,
                "configured_candidate_count": configured_candidate_count,
                "effective_candidate_count": effective,
                "support_bucket": (
                    "ge_16" if available_values >= 16 else
                    "8_15" if available_values >= 8 else
                    "4_7" if available_values >= 4 else
                    "lt_4"
                ),
            }
    artifact = {
        "version": UNIVERSE_VERSION,
        "pool_version": pool.get("version"),
        "pool_hash": (pool.get("metadata") or {}).get("pool_hash") or stable_hash(categories),
        "split_hash": split_hash,
        "candidate_source_partitions": ["teacher_calibration", "student_train"],
        "configured_candidate_count": configured_candidate_count,
        "attacker_profile_id": attacker_profile_id,
        "entries": entries,
    }
    artifact["universe_hash"] = stable_hash(artifact)
    return artifact


def lookup_candidate_universe(
    artifact: dict[str, Any] | None,
    *,
    dataset: str,
    category: str,
    attacker_profile_id: str,
) -> dict[str, Any]:
    if not artifact:
        return {
            "configured_candidate_count": None,
            "effective_candidate_count": None,
            "available_decoy_count": None,
            "support_bucket": "unavailable",
        }
    key = f"{str(dataset).lower()}|{category}|{attacker_profile_id}"
    value = (artifact.get("entries") or {}).get(key)
    if value is None:
        return {
            "configured_candidate_count": artifact.get("configured_candidate_count"),
            "effective_candidate_count": None,
            "available_decoy_count": None,
            "support_bucket": "unavailable",
        }
    return dict(value)
