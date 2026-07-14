from te_msi.parser.evaluation import evaluate_parser_quality


def _unit(span, category, risk=0.5):
    return {"span": span, "semantic_category": category, "privacy_risk": risk, "raw_content": category}


def test_parser_metrics_separate_span_category_joint_and_weighting() -> None:
    gold = [_unit([0, 4], "symptom", 0.8), _unit([10, 20], "diagnosis", 1.0), _unit([30, 35], "medication", 0.7)]
    predicted = [
        _unit([0, 4], "symptom"),             # exact + category
        _unit([10, 20], "symptom"),           # exact, wrong category
        _unit([31, 35], "medication"),        # IoU, category
        _unit([0, 4], "symptom"),             # duplicate prediction
    ]
    result = evaluate_parser_quality(gold, predicted, iou_threshold=0.5)
    assert result["span"]["exact"]["tp"] == 2
    assert result["span"]["iou"]["tp"] == 3
    assert result["category"]["accuracy_given_exact_span"] == 0.5
    assert result["joint"]["exact_span_and_category"]["tp"] == 1
    assert result["joint"]["iou_and_category"]["tp"] == 2
    assert result["confusion_matrix"]["diagnosis"]["symptom"] == 1
    assert 0 < result["privacy_weighted_recall"] < 1
    assert result["identity"] == {"support": 0, "matched": 0, "recall": None}
    assert result["identity_recall"] is None
    assert result["category"]["macro"]["label_universe"] == "union_of_gold_and_predicted_categories"
    assert result["category"]["macro_gold_supported"]["label_universe"] == "gold_supported_categories"


def test_evaluation_only_coarse_mapping_separates_ontology_mismatch() -> None:
    gold = [_unit([0, 10], "medical_history", 0.8)]
    predicted = [_unit([0, 10], "symptom")]
    fine = evaluate_parser_quality(gold, predicted)
    coarse = evaluate_parser_quality(gold, predicted, category_mapping={"symptom": "medical_history"})
    assert fine["joint"]["exact_span_and_category"]["tp"] == 0
    assert coarse["joint"]["exact_span_and_category"]["tp"] == 1
    assert coarse["category_mapping"]["scope"] == "evaluation_only"
