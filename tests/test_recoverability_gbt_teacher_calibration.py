import pytest

from te_msi.audit.recovery_calibration import (
    TEACHER_TEMPERATURE_ARTIFACT_VERSION,
    apply_recovery_calibration,
    calibrate_recovery_channels,
)


def _row(dataset, category, variant, logits, target=0):
    return {
        "dataset": dataset,
        "semantic_category": category,
        "variant": variant,
        "logits": logits,
        "target_index": target,
    }


def test_teacher_temperature_uses_dataset_category_then_dataset_then_global():
    variants = ("prior", "target_channel", "full_observation")
    calibration = [
        _row(dataset, category, variant, [2.0, 0.0])
        for dataset in ("medqa", "casehold")
        for category in ("age", "location")
        for variant in variants
        for _ in range(3)
    ]
    artifact = calibrate_recovery_channels(
        calibration, calibration,
        attacker_profile_id="profile", model_revision="model",
        dataset_hash="dataset", split_hash="split", min_support=2,
        artifact_version=TEACHER_TEMPERATURE_ARTIFACT_VERSION,
        use_dataset_hierarchy=True,
    )
    category = apply_recovery_calibration(
        [2.0, 0.0], target_index=0, channel="prior", semantic_category="age",
        dataset="medqa", artifact=artifact,
    )
    dataset = apply_recovery_calibration(
        [2.0, 0.0], target_index=0, channel="prior", semantic_category="unknown",
        dataset="medqa", artifact=artifact,
    )
    global_result = apply_recovery_calibration(
        [2.0, 0.0], target_index=0, channel="prior", semantic_category="unknown",
        dataset="wildchat", artifact=artifact,
    )
    assert category["calibration_backoff"] == "dataset_category"
    assert dataset["calibration_backoff"] == "dataset"
    assert global_result["calibration_backoff"] == "global"
    assert 0 <= category["calibrated_probability"] <= 1


def test_teacher_temperature_does_not_calibrate_without_score_vector():
    result = apply_recovery_calibration(
        [], target_index=-1, channel="prior", semantic_category="age",
        dataset="medqa", artifact=None,
    )
    assert result["raw_probability"] is None
    assert result["calibrated_probability"] is None
