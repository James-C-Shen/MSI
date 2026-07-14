from te_msi.exposure.recoverability_features import (
    OBSERVATION_FEATURES,
    PRIOR_FEATURES,
    TARGET_FEATURES,
    feature_schema_artifact,
    validate_feature_columns,
)


def test_channel_feature_schemas_are_nested_and_leakage_safe():
    assert set(PRIOR_FEATURES) < set(TARGET_FEATURES) < set(OBSERVATION_FEATURES)
    assert validate_feature_columns(PRIOR_FEATURES) == []
    assert validate_feature_columns(TARGET_FEATURES) == []
    assert validate_feature_columns(OBSERVATION_FEATURES) == []
    artifact = feature_schema_artifact()
    assert artifact["contains_raw_text"] is False
    assert artifact["contains_policy_name"] is False
    assert len(artifact["schema_hash"]) == 64
