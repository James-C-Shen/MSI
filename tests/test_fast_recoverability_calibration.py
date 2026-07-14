import json
from te_msi.exposure.fast_recoverability_calibration import load_fast_recoverability_calibration
from te_msi.exposure.recoverability import estimate_fast_recoverability_v2

def test_hierarchical_calibration_uses_supported_bucket(tmp_path):
    artifact={"version":"fast_recoverability_calibration_v2","min_support":2,"buckets":{"age|age_bucket|obfuscate":{"support":3,"mean_calibrated_prior_probability":.1,"mean_calibrated_target_probability":.4,"mean_calibrated_observation_probability":.6}}}
    path=tmp_path/"cal.json"; path.write_text(json.dumps(artifact)); loaded=load_fast_recoverability_calibration(path)
    result=estimate_fast_recoverability_v2({"raw_content":"65","semantic_category":"age"},{"action":"obfuscate","transformed_content":"older","metadata":{"transform":{"strategy":"age_bucket"}}},cloud_request_text="older",calibration=loaded)
    assert result.observation_probability==.6 and result.calibrated and result.support_count==3
