from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.metadata_exposure import estimate_metadata_exposure


def _observation():
    return {
        "visible_information_units": [
            {"semantic_category": "age", "content": "older adult"},
            {"semantic_category": "symptom", "content": "cough"},
        ]
    }


def test_metadata_exposure_components_and_visible_ratio():
    request = "Task type: medical_diagnosis\n1. [age] older adult\n2. [symptom] cough"
    score, details = estimate_metadata_exposure(
        {"task_type": "medical_diagnosis"},
        _observation(),
        request,
        num_total_units=4,
        config=FastTIEConfig(),
    )
    assert details["task_exposure"] == 1.0
    assert details["label_exposure"] > 0.0
    assert details["count_exposure"] == 0.5
    assert set(details["explicit_labels_found"]) == {"age", "symptom"}
    assert 0.0 <= score <= 1.0


def test_longer_request_does_not_reduce_length_exposure():
    config = FastTIEConfig()
    _, short = estimate_metadata_exposure({}, _observation(), "[age] value", 2, config)
    _, long = estimate_metadata_exposure({}, _observation(), "[age] " + "value " * 200, 2, config)
    assert long["length_exposure"] >= short["length_exposure"]
