"""Semantic preservation feature and cached embedding backend for Fast-TIE."""

from __future__ import annotations

from typing import Any, Protocol

from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.utils import clamp, normalize_text, transform_metadata


SEMANTIC_STRATEGY_PRIORS = {
    "local_only": 0.00,
    "raw_content": 1.00,
    "preserve_negated_phrase_for_safety": 1.00,
    "clinical_canonicalization": 0.90,
    "age_bucket": 0.75,
    "date_bucket": 0.65,
    "budget_range": 0.65,
    "coarse_location": 0.55,
    "disease_system_abstraction": 0.55,
    "clinical_category_abstraction": 0.50,
    "clinical_group": 0.50,
    "generic_abstract": 0.40,
    "generic_obfuscate": 0.55,
    "masked_identifier": 0.05,
    "masked_person_name": 0.05,
    "masked_phone_number": 0.05,
    "masked_email_address": 0.05,
    "masked_identity_document": 0.05,
    "identity_masking": 0.05,
    "budget_bucket": 0.65,
    "location_generalization": 0.55,
}


class SemanticSimilarityBackend(Protocol):
    def similarity(self, text_a: str, text_b: str) -> float:
        ...


class SentenceTransformerSimilarityBackend:
    def __init__(self, model_path: str, device: str = "cpu") -> None:
        self.model_path = model_path
        self.device = device
        self.model = None
        self.embedding_cache: dict[str, Any] = {}
        self.similarity_cache: dict[tuple[str, str], float] = {}
        self.model_load_count = 0
        self.encode_count = 0

    def preload(self) -> None:
        """Load the embedding model before the first exposure evaluation."""
        self._load()

    def _load(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_path, device=self.device)
            self.model_load_count += 1
        return self.model

    def _embedding(self, text: str):
        key = normalize_text(text)
        if key not in self.embedding_cache:
            model = self._load()
            encoded = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)
            self.embedding_cache[key] = encoded[0]
            self.encode_count += 1
        return self.embedding_cache[key]

    def similarity(self, text_a: str, text_b: str) -> float:
        key_a = normalize_text(text_a)
        key_b = normalize_text(text_b)
        pair = (key_a, key_b)
        reverse = (key_b, key_a)
        if pair in self.similarity_cache:
            return self.similarity_cache[pair]
        if reverse in self.similarity_cache:
            return self.similarity_cache[reverse]
        embedding_a = self._embedding(text_a)
        embedding_b = self._embedding(text_b)
        similarity = clamp(float(embedding_a @ embedding_b))
        self.similarity_cache[pair] = similarity
        return similarity


class NullSimilarityBackend:
    def similarity(self, text_a: str, text_b: str) -> float:
        del text_a, text_b
        return 0.0


def estimate_semantic_preservation(
    unit: dict[str, Any],
    allocated_unit: dict[str, Any],
    backend: SemanticSimilarityBackend | None,
    config: FastTIEConfig,
) -> tuple[float, dict[str, Any]]:
    action = str(allocated_unit.get("action", "local") or "local")
    visible = bool(allocated_unit.get("visible_to_cloud", action != "local"))
    raw_content = str(unit.get("raw_content", allocated_unit.get("raw_content", "")) or "")
    transformed_content = allocated_unit.get("transformed_content")
    raw = normalize_text(raw_content)
    transformed = normalize_text(transformed_content)
    transform = transform_metadata(allocated_unit)
    strategy = str(transform.get("strategy", "") or "")
    default = 0.40 if action == "abstract" else 0.55 if action == "obfuscate" else 0.0
    prior = clamp(SEMANTIC_STRATEGY_PRIORS.get(strategy, default))
    metadata: dict[str, Any] = {
        "embedding_similarity": None,
        "strategy_prior": prior,
        "strategy": strategy,
        "backend_used": False,
        "fallback_used": False,
        "backend_error": None,
    }

    if action == "local" or not visible or transformed_content is None:
        return 0.0, metadata
    if action == "retain":
        return 1.0, metadata
    if raw and raw == transformed:
        return 1.0, metadata
    if backend is None:
        metadata["fallback_used"] = True
        return prior, metadata
    try:
        cosine = clamp(backend.similarity(raw_content, str(transformed_content)))
        metadata["embedding_similarity"] = cosine
        metadata["backend_used"] = True
        score = config.semantic_embedding_weight * cosine + config.semantic_strategy_weight * prior
        return clamp(score), metadata
    except Exception as exc:
        metadata["fallback_used"] = True
        metadata["backend_error"] = f"{type(exc).__name__}: {exc}"
        return prior, metadata
