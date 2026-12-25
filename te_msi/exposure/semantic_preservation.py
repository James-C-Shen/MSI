"""Semantic preservation with real MiniLM embedding backend.

Provides a unified ``MiniLMSimilarityBackend`` that supports three modes:

* ``auto`` — try SentenceTransformer first, fall back to transformers mean-pooling
* ``sentence_transformers`` — sentence-transformers only
* ``transformers`` — transformers AutoModel with mean pooling (bypasses
  SentenceTransformer Pooling config incompatibility)

The backend uses attention-mask mean pooling, L2 normalization, and cosine
similarity.  All embeddings are cached and shared across policies.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import torch

import numpy as np

from te_msi.exposure.config import FastTIEConfig
from te_msi.exposure.utils import clamp, normalize_text, transform_metadata

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strategy priors (unchanged)
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class SemanticBackendUnavailableError(RuntimeError):
    """Raised when a real MiniLM backend is required but unavailable."""


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class SemanticSimilarityBackend(Protocol):
    def similarity(self, text_a: str, text_b: str) -> float: ...

    def diagnostics(self) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Unified MiniLM backend
# ---------------------------------------------------------------------------


class MiniLMSimilarityBackend:
    """Real MiniLM embedding backend with configurable loading strategy.

    Modes
    -----
    ``auto``
        Try SentenceTransformer first; if it fails due to Pooling config
        incompatibility, fall back to ``transformers.AutoModel`` with
        attention-mask mean pooling.
    ``sentence_transformers``
        Only use SentenceTransformer.  Fail hard if it cannot load.
    ``transformers``
        Skip SentenceTransformer entirely.  Use ``AutoModel`` mean pooling.
        **Recommended for the current server environment** where the local
        MiniLM checkpoint has a ``1_Pooling/config.json`` that is
        incompatible with newer sentence-transformers.
    """

    VALID_MODES = {"auto", "sentence_transformers", "transformers"}

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        backend_mode: str = "auto",
        local_files_only: bool = True,
    ) -> None:
        if backend_mode not in self.VALID_MODES:
            raise ValueError(
                f"Unknown backend_mode={backend_mode!r}; must be one of {sorted(self.VALID_MODES)}"
            )

        self.model_path = model_path
        self.device = device
        self.backend_mode = backend_mode
        self.local_files_only = local_files_only

        # Loaded model references (one or the other, never both)
        self.model: Any = None
        self.tokenizer: Any = None

        # Caches
        self.embedding_cache: dict[str, np.ndarray] = {}
        self.similarity_cache: dict[tuple[str, str], float] = {}

        # Counters
        self.model_load_count: int = 0
        self.encode_count: int = 0
        self.encoded_text_count: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0

        # Internal state
        self._load_attempted: bool = False
        self._load_error: str | None = None
        self._primary_backend_error: str | None = None
        self._active_backend: str | None = None
        self._using_real_embeddings: bool = False
        self._backend_fallback_used: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode_texts(self, texts: list[str]) -> dict[str, np.ndarray]:
        """Encode *texts* with the active backend, reading/writing the cache."""
        self._ensure_loaded()
        if not self._using_real_embeddings:
            raise SemanticBackendUnavailableError(
                f"No real MiniLM backend is available. "
                f"Requested mode: {self.backend_mode}. "
                f"Final error: {self._load_error}"
            )

        # Normalize + deduplicate
        normalized = [self._normalize_cache_text(t) for t in texts]
        unique = list(dict.fromkeys(normalized))  # preserve order, drop dups

        missing = [k for k in unique if k not in self.embedding_cache]
        if not missing:
            self.cache_hits += len(unique)
            return {k: self.embedding_cache[k] for k in normalized}

        self.cache_misses += len(missing)

        if self._active_backend == "sentence_transformers":
            embeddings = self._encode_st(missing)
        elif self._active_backend == "transformers_mean_pooling":
            embeddings = self._encode_transformers(missing)
        else:
            raise SemanticBackendUnavailableError(
                f"Unknown active backend: {self._active_backend}"
            )

        self.encode_count += 1
        self.encoded_text_count += len(missing)
        for key, emb in zip(missing, embeddings):
            self.embedding_cache[key] = emb.astype(np.float32)

        return {k: self.embedding_cache[k] for k in normalized}

    def prewarm(self, texts: list[str]) -> None:
        """Pre-compute embeddings for *texts* so subsequent similarity calls hit the cache."""
        self.encode_texts(texts)

    def similarity(self, text_a: str, text_b: str) -> float:
        """Cosine similarity between two texts via the active MiniLM backend."""
        self._ensure_loaded()
        if not self._using_real_embeddings:
            raise SemanticBackendUnavailableError(
                f"No real MiniLM backend is available. "
                f"Requested mode: {self.backend_mode}. "
                f"Final error: {self._load_error}"
            )

        key_a = self._normalize_cache_text(text_a)
        key_b = self._normalize_cache_text(text_b)

        if key_a == key_b:
            return 1.0

        pair: tuple[str, str] = tuple(sorted((key_a, key_b)))  # type: ignore[assignment]
        if pair in self.similarity_cache:
            self.cache_hits += 1
            return self.similarity_cache[pair]

        self.cache_misses += 1
        emb_map = self.encode_texts([text_a, text_b])
        emb_a = emb_map[key_a]
        emb_b = emb_map[key_b]

        sim = float(np.dot(emb_a, emb_b))
        sim = clamp(sim)
        self.similarity_cache[pair] = sim
        return sim

    def diagnostics(self) -> dict[str, Any]:
        return {
            "requested_backend_mode": self.backend_mode,
            "active_backend": self._active_backend,
            "using_real_embeddings": self._using_real_embeddings,
            "load_attempted": self._load_attempted,
            "model_load_count": self.model_load_count,
            "encode_count": self.encode_count,
            "encoded_text_count": self.encoded_text_count,
            "embedding_cache_size": len(self.embedding_cache),
            "similarity_cache_size": len(self.similarity_cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "backend_fallback_used": self._backend_fallback_used,
            "primary_backend_error": self._primary_backend_error,
            "final_backend_error": self._load_error,
            "model_path": self.model_path,
            "device": self.device,
        }

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            # Never re-attempt; succeed or raise the original error
            if self._using_real_embeddings:
                return
            raise SemanticBackendUnavailableError(
                f"MiniLM backend failed to load. "
                f"Requested mode: {self.backend_mode}. "
                f"Final error: {self._load_error}"
            )

        self._load_attempted = True

        try:
            if self.backend_mode == "transformers":
                self._load_transformers_backend()
            elif self.backend_mode == "sentence_transformers":
                self._load_sentence_transformers()
            else:  # auto
                try:
                    self._load_sentence_transformers()
                except Exception as exc:
                    self._primary_backend_error = f"{type(exc).__name__}: {exc}"
                    logger.info(
                        "SentenceTransformer backend unavailable (%s); "
                        "falling back to transformers mean-pooling.",
                        self._primary_backend_error,
                    )
                    self._load_transformers_backend()
                    self._backend_fallback_used = True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.error("All MiniLM backends failed: %s", self._load_error)

    # ------------------------------------------------------------------
    # SentenceTransformer backend
    # ------------------------------------------------------------------

    def _load_sentence_transformers(self) -> None:
        from sentence_transformers import SentenceTransformer

        # Recent sentence-transformers releases accept ``local_files_only``;
        # keep a small compatibility fallback for older releases while making
        # the transformers backend the authoritative no-download path.
        try:
            self.model = SentenceTransformer(
                self.model_path,
                device=self.device,
                local_files_only=self.local_files_only,
            )
        except TypeError:
            if self.local_files_only:
                raise
            self.model = SentenceTransformer(self.model_path, device=self.device)
        self._active_backend = "sentence_transformers"
        self._using_real_embeddings = True
        self.model_load_count += 1

    def _encode_st(self, texts: list[str]) -> list[np.ndarray]:
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [embeddings[i] for i in range(len(texts))]

    # ------------------------------------------------------------------
    # Transformers AutoModel backend (mean pooling)
    # ------------------------------------------------------------------

    def _load_transformers_backend(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=self.local_files_only,
        )
        self.model = AutoModel.from_pretrained(
            self.model_path,
            local_files_only=self.local_files_only,
        )
        self.model.to(self.device)
        self.model.eval()

        self._active_backend = "transformers_mean_pooling"
        self._using_real_embeddings = True
        self.model_load_count += 1

    @staticmethod
    def _mean_pooling(
        token_embeddings: "torch.Tensor",
        attention_mask: "torch.Tensor",
    ) -> "torch.Tensor":
        import torch

        expanded_mask = (
            attention_mask.unsqueeze(-1)
            .expand(token_embeddings.size())
            .to(token_embeddings.dtype)
        )
        summed = torch.sum(token_embeddings * expanded_mask, dim=1)
        token_counts = torch.clamp(expanded_mask.sum(dim=1), min=1e-9)
        return summed / token_counts

    def _encode_transformers(self, texts: list[str]) -> list[np.ndarray]:
        import torch
        import torch.nn.functional as F  # noqa: N812

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)

        # last_hidden_state or fallback to outputs[0]
        token_embeddings = getattr(outputs, "last_hidden_state", None)
        if token_embeddings is None:
            token_embeddings = outputs[0]

        pooled = self._mean_pooling(token_embeddings, encoded["attention_mask"])
        pooled = F.normalize(pooled, p=2, dim=1)

        return [pooled[i].cpu().numpy() for i in range(pooled.shape[0])]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_cache_text(text: str) -> str:
        return " ".join(str(text).strip().split())


# ---------------------------------------------------------------------------
# Legacy compatibility aliases
# ---------------------------------------------------------------------------

# Keep the old class name working for any external references but delegate
# to the unified backend.
SentenceTransformerSimilarityBackend = MiniLMSimilarityBackend  # type: ignore[misc]


class NullSimilarityBackend:
    def similarity(self, text_a: str, text_b: str) -> float:
        del text_a, text_b
        return 0.0

    def diagnostics(self) -> dict[str, Any]:
        return {
            "active_backend": None,
            "using_real_embeddings": False,
            "model_load_count": 0,
        }


# ---------------------------------------------------------------------------
# Semantic preservation estimator
# ---------------------------------------------------------------------------


def estimate_semantic_preservation(
    unit: dict[str, Any],
    allocated_unit: dict[str, Any],
    backend: SemanticSimilarityBackend | None,
    config: FastTIEConfig,
) -> tuple[float, dict[str, Any]]:
    """Estimate semantic preservation for one allocated unit.

    Returns ``(score, metadata)``.  When a real MiniLM backend is available
    the score blends embedding similarity and strategy prior:

        S = w_e * cosine + w_s * prior

    If the backend is unavailable *and* ``config.strict_real_semantic_backend``
    is ``True``, a ``SemanticBackendUnavailableError`` propagates upward.
    Otherwise a strategy-prior fallback is used.
    """
    action = str(allocated_unit.get("action", "local") or "local")
    visible = bool(allocated_unit.get("visible_to_cloud", action != "local"))
    raw_content = str(unit.get("raw_content", allocated_unit.get("raw_content", "")) or "")
    transformed_content = allocated_unit.get("transformed_content")
    raw_norm = normalize_text(raw_content)
    transformed_norm = normalize_text(transformed_content)
    transform = transform_metadata(allocated_unit)
    strategy = str(transform.get("strategy", "") or "")
    default = 0.40 if action == "abstract" else 0.55 if action == "obfuscate" else 0.0
    prior = clamp(SEMANTIC_STRATEGY_PRIORS.get(strategy, default))

    metadata: dict[str, Any] = {
        "embedding_similarity": None,
        "strategy_prior": prior,
        "combined_score": None,
        "strategy": strategy,
        "backend_used": False,
        "backend_type": None,
        "backend_fallback_used": False,
        "strategy_prior_fallback_used": False,
        "fallback_used": False,
        "backend_error": None,
    }

    # No cloud exposure → no semantic loss
    if action == "local" or not visible or transformed_content is None:
        metadata["combined_score"] = 0.0
        return 0.0, metadata

    # Exact match → perfect preservation
    if action == "disclose":
        metadata["combined_score"] = 1.0
        metadata["strategy_prior_fallback_used"] = False
        return 1.0, metadata

    if raw_norm and raw_norm == transformed_norm:
        metadata["combined_score"] = 1.0
        metadata["strategy_prior_fallback_used"] = False
        return 1.0, metadata

    # No backend configured → strategy prior
    if backend is None:
        if config.strict_real_semantic_backend:
            raise SemanticBackendUnavailableError(
                "strict_real_semantic_backend=True but no semantic backend/model path was configured"
            )
        metadata["fallback_used"] = True
        metadata["strategy_prior_fallback_used"] = True
        metadata["backend_error"] = "semantic_backend_not_configured"
        metadata["combined_score"] = prior
        return prior, metadata

    # Try real embedding
    try:
        cosine = clamp(backend.similarity(raw_content, str(transformed_content)))
        metadata["embedding_similarity"] = cosine
        metadata["backend_used"] = True

        # Determine backend type
        if hasattr(backend, "diagnostics"):
            diag = backend.diagnostics()
            metadata["backend_type"] = diag.get("active_backend")
            metadata["backend_fallback_used"] = diag.get("backend_fallback_used", False)
            metadata["strategy_prior_fallback_used"] = False
            metadata["fallback_used"] = False
        else:
            metadata["backend_type"] = "unknown"

        score = config.semantic_embedding_weight * cosine + config.semantic_strategy_weight * prior
        metadata["combined_score"] = clamp(score)
        return clamp(score), metadata

    except SemanticBackendUnavailableError:
        if config.strict_real_semantic_backend:
            raise
        metadata["fallback_used"] = True
        metadata["strategy_prior_fallback_used"] = True
        metadata["backend_error"] = "SemanticBackendUnavailableError"
        metadata["combined_score"] = prior
        return prior, metadata

    except Exception as exc:
        if config.strict_real_semantic_backend:
            raise
        metadata["fallback_used"] = True
        metadata["strategy_prior_fallback_used"] = True
        metadata["backend_error"] = f"{type(exc).__name__}: {exc}"
        metadata["combined_score"] = prior
        return prior, metadata
