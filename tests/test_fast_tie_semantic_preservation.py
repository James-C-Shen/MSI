from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.semantic_preservation import estimate_semantic_preservation


class FakeSimilarityBackend:
    def similarity(self, text_a, text_b):
        mapping = {
            ("65-year-old", "older adult"): 0.80,
            ("cough", "a respiratory symptom"): 0.65,
        }
        return mapping.get((text_a, text_b), 0.50)


class FailingSimilarityBackend:
    def similarity(self, text_a, text_b):
        del text_a, text_b
        raise RuntimeError("simulated embedding failure")


def _allocated(action, transformed=None, strategy="", visible=True):
    return {
        "action": action,
        "transformed_content": transformed,
        "visible_to_cloud": visible,
        "metadata": {"transform": {"strategy": strategy}},
    }


def test_semantic_preservation_rules_and_fake_backend():
    config = FastTIEConfig()
    age = {"raw_content": "65-year-old"}
    assert estimate_semantic_preservation(age, _allocated("local", visible=False), None, config)[0] == 0.0
    assert estimate_semantic_preservation(age, _allocated("retain", "65-year-old"), None, config)[0] == 1.0
    assert estimate_semantic_preservation(age, _allocated("obfuscate", "65-year-old"), None, config)[0] == 1.0
    score, metadata = estimate_semantic_preservation(
        age,
        _allocated("obfuscate", "older adult", "age_bucket"),
        FakeSimilarityBackend(),
        config,
    )
    assert 0.0 < score < 1.0
    assert metadata["backend_used"] is True
    assert metadata["embedding_similarity"] == 0.80


def test_semantic_backend_failure_falls_back_to_strategy_prior():
    config = FastTIEConfig()
    score, metadata = estimate_semantic_preservation(
        {"raw_content": "65-year-old"},
        _allocated("obfuscate", "older adult", "age_bucket"),
        FailingSimilarityBackend(),
        config,
    )
    assert score == 0.75
    assert metadata["fallback_used"] is True
    assert "simulated embedding failure" in metadata["backend_error"]
