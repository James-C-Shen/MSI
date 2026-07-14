"""Shared cached candidate scoring and target statistics."""

from __future__ import annotations

from typing import Any

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.logprob_scorer import (
    CONTINUATION_FORMAT_VERSION,
    PROMPT_TEMPLATE_VERSION,
    SCORING_MODE_VERSION,
    SCORER_VERSION,
    CandidateLogProbScorer,
)
from te_msi.audit.schemas import CandidateScore
from te_msi.audit.utils import normalize_text, stable_hash


def _candidate_from_dict(value: dict[str, Any]) -> CandidateScore:
    return CandidateScore(
        candidate=str(value.get("candidate", "")),
        normalized_candidate=str(value.get("normalized_candidate", normalize_text(value.get("candidate", "")))),
        total_logprob=float(value.get("total_logprob", -1e9)),
        mean_logprob=float(value.get("mean_logprob", -1e9)),
        token_count=int(value.get("token_count", 0)),
        probability=float(value.get("probability", 0.0)),
        rank=int(value.get("rank", 0)),
        is_target=bool(value.get("is_target", False)),
        raw_softmax_probability=value.get("raw_softmax_probability", value.get("probability")),
        calibrated_probability=value.get("calibrated_probability"),
    )


def score_with_cache(
    scorer: CandidateLogProbScorer,
    cache: AttackCache,
    prompt_text: str,
    candidates: list[str],
    target: str,
    attack_type: str,
    target_category: str,
    attacker_profile_id: str = "unspecified",
    *,
    channel_variant: str | None = None,
    locator_mode: str | None = None,
    dtype: str | None = None,
    model_revision: str | None = None,
    temperature: float | None = None,
) -> tuple[list[CandidateScore], bool, str]:
    config_hash = stable_hash({
        "temperature": getattr(scorer, "temperature", 1.0),
        "batch_size": getattr(scorer, "batch_size", None),
        "max_prompt_length": getattr(scorer, "max_prompt_length", None),
        "max_candidate_tokens": getattr(scorer, "max_candidate_tokens", None),
    })
    candidate_hash = stable_hash([normalize_text(value) for value in candidates])
    key = stable_hash({
        "attacker_model_id": scorer.model_path,
        "attacker_revision": model_revision or getattr(scorer, "model_revision", scorer.model_path),
        "attack_type": attack_type,
        "channel_variant": channel_variant or attack_type,
        "locator_mode": locator_mode or "unspecified",
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "scorer_version": SCORER_VERSION,
        "continuation_format_version": CONTINUATION_FORMAT_VERSION,
        "scoring_mode_version": SCORING_MODE_VERSION,
        "attacker_profile_id": attacker_profile_id,
        "tokenizer_class": type(getattr(scorer, "tokenizer", None)).__name__ if getattr(scorer, "tokenizer", None) is not None else "unloaded",
        "target_category": normalize_text(target_category),
        "normalized_context": normalize_text(prompt_text),
        "candidate_pool_hash": candidate_hash,
        "candidate_set_hash": candidate_hash,
        "temperature": temperature if temperature is not None else scorer.temperature,
        "dtype": dtype or getattr(scorer, "dtype_name", "unspecified"),
        "scorer_config_hash": config_hash,
    })
    cached = cache.get(key)
    if cached is not None and isinstance(cached.get("candidate_scores"), list):
        return [_candidate_from_dict(value) for value in cached["candidate_scores"]], True, key
    scores = scorer.score_candidates(prompt_text, candidates, target)
    cache.put(key, {
        "attack_type": attack_type,
        "target_category": target_category,
        "candidate_scores": [score.to_dict() for score in scores],
        "target_probability": next((score.probability for score in scores if score.is_target), None),
        "diagnostics": scorer.diagnostics(),
    })
    return scores, False, key


def target_score_stats(scores: list[CandidateScore]) -> tuple[CandidateScore | None, CandidateScore | None]:
    target = next((score for score in scores if score.is_target), None)
    top = min(scores, key=lambda score: score.rank) if scores else None
    return target, top
