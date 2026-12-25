"""Persistence and integrity checks for Recoverability GBT artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib

from te_msi.exposure.recoverability_gbt import (
    GBTRecoverabilityArtifactMetadata,
    GBTRecoverabilityEstimator,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_gbt_estimator(path: str, **compatibility: Any) -> GBTRecoverabilityEstimator:
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Recoverability GBT artifact not found: {artifact_path}")
    actual_hash = _sha256(artifact_path)
    hash_path = artifact_path.parent / "artifact.sha256"
    if not hash_path.is_file():
        raise ValueError(f"Recoverability GBT hash sidecar is missing: {hash_path}")
    expected_hash = hash_path.read_text(encoding="utf-8").split()[0]
    if actual_hash != expected_hash:
        raise ValueError("Recoverability GBT artifact SHA-256 mismatch")
    bundle = joblib.load(artifact_path)
    metadata = GBTRecoverabilityArtifactMetadata(**bundle["metadata"])
    metadata.artifact_hash = actual_hash
    estimator = GBTRecoverabilityEstimator(
        bundle["models"],
        metadata,
        calibrators=bundle.get("calibrators"),
    )
    expected_features = {key: tuple(value) for key, value in estimator.channel_features.items()}
    bundled_features = {key: tuple(value) for key, value in bundle.get("channel_features", {}).items()}
    if bundled_features != expected_features:
        raise ValueError("Recoverability GBT channel feature schema mismatch")
    estimator.assert_compatible(**compatibility)
    return estimator
