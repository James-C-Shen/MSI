from te_msi.parser.gliner_extractor import GLiNERCandidateExtractor


class ScoredModel:
    def __init__(self):
        self.threshold = None

    def predict_entities(self, text, labels, threshold=0.5):
        self.threshold = threshold
        return [
            {"text": "cough", "label": "symptom", "start": 0, "end": 5, "score": 0.4},
            {"text": "asthma", "label": "disease", "start": 6, "end": 12, "score": 0.4},
        ]


def test_per_label_threshold_overrides_global_without_rerunning_model() -> None:
    model = ScoredModel()
    extractor = GLiNERCandidateExtractor(model=model, include_fallback=False, threshold=0.5, label_thresholds={"symptom": 0.35})
    entities = extractor._predict("cough asthma")
    assert model.threshold == 0.35
    assert [entity["label"] for entity in entities] == ["symptom"]
    assert extractor.threshold_for_label("disease") == 0.5


def test_threshold_resolution_accepts_provider_or_canonical_label() -> None:
    extractor = GLiNERCandidateExtractor(label_thresholds={"diagnosis": 0.6, "lab_result": 0.4})
    assert extractor.threshold_for_label("disease") == 0.6
    assert extractor.threshold_for_label("lab result") == 0.4
