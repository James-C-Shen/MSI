"""Persistence and integrity checks for Recoverability GBT artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

from te_msi.exposure.recoverability_features import feature_schema_artifact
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


def save_gbt_estimator(estimator: GBTRecoverabilityEstimator, path: str) -> str:
    artifact_path = Path(path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "models": estimator.models,
        "calibrators": estimator.calibrators,
        "metadata": estimator.metadata.to_dict(),
        "channel_features": estimator.channel_features,
    }, artifact_path, compress=3)
    artifact_hash = _sha256(artifact_path)
    estimator.metadata.artifact_hash = artifact_hash
    sidecar = artifact_path.parent
    (sidecar / "artifact.sha256").write_text(f"{artifact_hash}  {artifact_path.name}\n", encoding="utf-8")
    (sidecar / "metadata.json").write_text(
        json.dumps(estimator.metadata.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (sidecar / "feature_schema.json").write_text(
        json.dumps(feature_schema_artifact(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return artifact_hash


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
