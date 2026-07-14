import json

from tests.test_recoverability_gbt_feature_parity import _fixture
from te_msi.exposure.recoverability_features import extract_recoverability_features_from_audit_row


def test_extracted_features_do_not_persist_sensitive_text_or_policy():
    row, audit, *_rest, universe = _fixture()
    features = extract_recoverability_features_from_audit_row(
        row, audit, unit_id="I1", candidate_universe=universe, attacker_profile_id="profile"
    )
    serialized = json.dumps(features)
    assert "Alice 42" not in serialized
    assert "A*** 42" not in serialized
    assert "Please discuss" not in serialized
    assert "privacy_first" not in serialized
