"""Opt-in smoke test for the real Fast-TIE sentence embedding backend."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

try:
    import pytest
except ImportError:
    class _FallbackMark:
        @staticmethod
        def integration(target):
            return target

        requires_model = integration

    class _FallbackPytest:
        mark = _FallbackMark()

    pytest = _FallbackPytest()

from te_msi.exposure.semantic_preservation import SentenceTransformerSimilarityBackend


@pytest.mark.integration
@pytest.mark.requires_model
class FastTIERealEmbeddingSmokeTests(unittest.TestCase):
    def test_real_similarity_loads_once_and_uses_cache(self) -> None:
        if os.environ.get("RUN_TEMSI_REAL_EMBEDDINGS") != "1":
            self.skipTest("Set RUN_TEMSI_REAL_EMBEDDINGS=1 to run the embedding smoke test")
        model_path = Path(
            os.environ.get(
                "TEMSI_EMBEDDING_MODEL_PATH",
                "/home/shenchenxi/models/all-MiniLM-L6-v2",
            )
        )
        if not model_path.exists():
            self.skipTest(f"Embedding model path does not exist: {model_path}")
        backend = SentenceTransformerSimilarityBackend(str(model_path), device="cpu")
        first = backend.similarity("65-year-old", "older adult")
        second = backend.similarity("65-year-old", "older adult")
        self.assertGreaterEqual(first, 0.0)
        self.assertLessEqual(first, 1.0)
        self.assertEqual(first, second)
        self.assertEqual(backend.model_load_count, 1)
        self.assertEqual(backend.encode_count, 2)
        self.assertEqual(len(backend.embedding_cache), 2)
        self.assertEqual(len(backend.similarity_cache), 1)


if __name__ == "__main__":
    unittest.main()
