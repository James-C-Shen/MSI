import numpy as np

from te_msi.audit.recovery_calibration import BRIER_DEFINITION_VERSION, TEACHER_TEMPERATURE_ARTIFACT_VERSION
from te_msi.audit.compact_teacher_store import (
    read_calibrated_label_shard,
    validate_calibrated_label_shard,
    write_calibrated_label_shard,
)
from tests.compact_teacher_test_helpers import write_fixture


def _artifact():
    return {
        "version": TEACHER_TEMPERATURE_ARTIFACT_VERSION,
        "brier_definition_version": BRIER_DEFINITION_VERSION,
        "global_temperature": {"prior": 1.0, "target": 1.0, "observation": 1.0},
        "per_dataset_category_temperatures": {}, "per_dataset_category_support_counts": {},
        "per_dataset_temperatures": {}, "per_dataset_support_counts": {},
        "artifact_hash": "temperature-hash",
    }


def test_label_shard_is_aligned_float32_and_deterministic_obs_is_one(tmp_path):
    write_fixture(tmp_path, deterministic=True)
    write_calibrated_label_shard(tmp_path, shard_id=0, temperature_artifact=_artifact())
    labels = read_calibrated_label_shard(tmp_path, 0)
    assert labels["calibrated_probabilities"].dtype == np.float32
    assert labels["calibrated_probabilities"].shape == (1, 3)
    assert labels["calibrated_probabilities"][0, 2] == 1.0
    assert labels["calibration_keys"][0, 2] == "deterministic"
    assert labels["calibrated_flags"].all()
    assert validate_calibrated_label_shard(
        tmp_path, 0, temperature_artifact_hash="temperature-hash"
    )["valid"]
    assert not validate_calibrated_label_shard(
        tmp_path, 0, temperature_artifact_hash="other-temperature"
    )["valid"]
