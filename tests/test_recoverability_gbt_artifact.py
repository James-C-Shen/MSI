import subprocess
import sys

from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator
from tests.recoverability_gbt_test_helpers import metadata, synthetic_rows


def test_artifact_hash_and_fresh_process_load(tmp_path):
    estimator = GBTRecoverabilityEstimator.fit(synthetic_rows(), metadata=metadata())
    path = tmp_path / "recoverability_gbt_smoke_v1.joblib"
    digest = estimator.save(str(path))
    assert len(digest) == 64
    assert (tmp_path / "artifact.sha256").is_file()
    completed = subprocess.run(
        [sys.executable, "-c", (
            "from te_msi.exposure.recoverability_gbt import GBTRecoverabilityEstimator; "
            f"e=GBTRecoverabilityEstimator.load({str(path)!r}, attacker_profile_id='test_profile', "
            "candidate_count_policy=16); print(e.metadata.artifact_hash)"
        )],
        check=True, capture_output=True, text=True,
    )
    assert completed.stdout.strip() == digest
