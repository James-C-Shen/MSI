"""All-disclose response similarity using a shared semantic backend."""

from __future__ import annotations

from typing import Any

from te_msi.exposure.semantic_preservation import SemanticSimilarityBackend
from te_msi.exposure.utils import clamp


class ReferenceSimilarityEvaluator:
    def __init__(self, backend: SemanticSimilarityBackend | None) -> None:
        self.backend = backend
        self.calls = 0
        self.failures = 0

    def similarity(self, candidate_response: str, reference_response: str, is_reference: bool = False) -> float:
        candidate = str(candidate_response or "").strip()
        reference = str(reference_response or "").strip()
        if not candidate or not reference:
            return 0.0
        if is_reference or candidate == reference:
            return 1.0
        if self.backend is None:
            self.failures += 1
            return 0.0
        try:
            self.calls += 1
            return clamp(self.backend.similarity(candidate, reference))
        except Exception:
            self.failures += 1
            return 0.0

    def diagnostics(self) -> dict[str, Any]:
        return {
            "backend_class": type(self.backend).__name__ if self.backend is not None else None,
            "calls": self.calls,
            "failures": self.failures,
            "embedding_cache_size": len(getattr(self.backend, "embedding_cache", {})),
            "similarity_cache_size": len(getattr(self.backend, "similarity_cache", {})),
            "model_load_count": int(getattr(self.backend, "model_load_count", 0)),
        }
