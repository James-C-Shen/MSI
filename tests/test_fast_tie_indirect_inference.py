from te_msi.exposure.indirect_inference import estimate_indirect_inference


def _base(uid, category, visible=True, score=1.0):
    return {
        "unit_id": uid,
        "semantic_category": category,
        "visible_to_cloud": visible,
        "direct_visibility": score,
        "recoverability": score,
        "semantic_preservation": score,
    }


def test_visible_symptom_creates_diagnosis_inference():
    score, metadata = estimate_indirect_inference(
        {"id": "I2", "semantic_category": "diagnosis"},
        [_base("I1", "symptom")],
        "medical",
    )
    assert score > 0.0
    assert metadata["contributors"][0]["source_category"] == "symptom"


def test_age_to_person_name_inference_is_very_low():
    score, _ = estimate_indirect_inference(
        {"id": "I2", "semantic_category": "person_name"},
        [_base("I1", "age")],
        "medical",
    )
    assert 0.0 < score < 0.05


def test_no_graph_edge_and_self_source_produce_zero():
    score, _ = estimate_indirect_inference(
        {"id": "I1", "semantic_category": "task_goal"},
        [_base("I1", "symptom"), _base("I2", "unknown")],
        "medical",
    )
    assert score == 0.0
