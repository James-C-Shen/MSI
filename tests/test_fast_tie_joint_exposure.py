from te_msi.exposure.joint_exposure import estimate_joint_exposure
from te_msi.exposure.schemas import UnitExposureFeatures


def _feature(uid, category, exposure=1.0):
    return UnitExposureFeatures(
        unit_id=uid,
        semantic_category=category,
        action="retain",
        privacy_risk=0.8,
        task_dependency=0.5,
        raw_content=category,
        transformed_content=category,
        visible_to_cloud=True,
        direct_visibility=exposure,
        recoverability=exposure,
        semantic_preservation=exposure,
        indirect_inference=0.0,
        learnable_exposure=exposure,
        sensitive_exposure=0.8 * exposure,
        avoidable_exposure=0.4 * exposure,
    )


def test_direct_identity_condition_activates():
    score, records = estimate_joint_exposure(
        [_feature("I1", "person_name"), _feature("I2", "diagnosis")],
        "medical",
    )
    record = next(item for item in records if item.template_name == "direct_identity_condition")
    assert record.activated is True
    assert record.joint_score > 0.0
    assert 0.0 <= score <= 1.0


def test_age_alone_does_not_activate_medical_templates():
    score, records = estimate_joint_exposure([_feature("I1", "age")], "medical")
    assert score == 0.0
    assert not any(record.activated for record in records)


def test_quasi_identifier_condition_activates():
    score, records = estimate_joint_exposure(
        [_feature("I1", "age"), _feature("I2", "gender"), _feature("I3", "medical_history")],
        "medical",
    )
    record = next(item for item in records if item.template_name == "quasi_identifier_condition")
    assert record.activated is True
    assert record.joint_score > 0.0
    assert 0.0 <= score <= 1.0
