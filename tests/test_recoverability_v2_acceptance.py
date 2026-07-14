from scripts.check_recoverability_v2 import check

def test_static_acceptance_accepts_valid_entity_max_record():
    metadata={"mode":"final","source":"raw_value_found_in_actual_request","actual_request_available":True,"request_boundary_checked":True,"calibrated":False,"warnings":[],"metadata":{"strategy":"raw_content"}}
    row={"policy_name":"all_retain","minimal_cloud_request":"aspirin","fast_tie":{"unit_exposures":[{"unit_id":"I1","entity_group_id":"E1","raw_content":"aspirin","action":"retain","semantic_category":"medication","prior_recoverability":.1,"target_channel_recoverability":1.0,"observation_recoverability":1.0,"contextual_recovery_gain":0.0,"normalized_contextual_gain":0.0,"residual_over_direct":0.0,"recoverability_metadata":metadata}],"entity_exposures":[{"entity_group_id":"E1","entity_observation_probability":1.0}]}}
    report=check([row]); assert report["passed"],report["failures"]
