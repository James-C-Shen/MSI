from te_msi.exposure.entity_recoverability import aggregate_entity_recoverability
from te_msi.exposure.recoverability import estimate_fast_recoverability_v2


def test_same_entity_visible_elsewhere_and_entity_max():
    mentions=[
        {"unit_id":"I1","mention_id":"I1","entity_group_id":"E1","raw_content":"aspirin","action":"local","visible_to_cloud":False},
        {"unit_id":"I7","mention_id":"I7","entity_group_id":"E1","raw_content":"aspirin","action":"retain","visible_to_cloud":True},
    ]
    estimate=estimate_fast_recoverability_v2(mentions[0],mentions[0],cloud_request_text="aspirin",entity_mentions=mentions)
    assert estimate.observation_probability==1
    assert estimate.source=="same_entity_visible_elsewhere"
    records=aggregate_entity_recoverability([
        {"unit_id":"I1","entity_group_id":"E1","action":"local","observation_recoverability":0.2,"prior_recoverability":0.1,"target_channel_recoverability":0.1},
        {"unit_id":"I7","entity_group_id":"E1","action":"retain","observation_recoverability":1.0,"prior_recoverability":0.1,"target_channel_recoverability":1.0},
    ])
    assert records[0]["entity_observation_probability"]==1.0
