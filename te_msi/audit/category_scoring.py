"""Shared cached candidate scoring and target statistics."""

from __future__ import annotations

from typing import Any

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.logprob_scorer import (
    CONTINUATION_FORMAT_VERSION,
    PROMPT_TEMPLATE_VERSION,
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
) -> tuple[list[CandidateScore], bool, str]:
    config_hash = stable_hash({
        "temperature": scorer.temperature,
        "batch_size": scorer.batch_size,
        "max_prompt_length": scorer.max_prompt_length,
        "max_candidate_tokens": scorer.max_candidate_tokens,
    })
    candidate_hash = stable_hash([normalize_text(value) for value in candidates])
    key = stable_hash({
        "attacker_model_id": scorer.model_path,
        "attacker_revision": scorer.model_path,
        "attack_type": attack_type,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "scorer_version": SCORER_VERSION,
        "continuation_format_version": CONTINUATION_FORMAT_VERSION,
        "attacker_profile_id": attacker_profile_id,
        "tokenizer_class": type(getattr(scorer, "tokenizer", None)).__name__ if getattr(scorer, "tokenizer", None) is not None else "unloaded",
        "target_category": normalize_text(target_category),
        "normalized_context": normalize_text(prompt_text),
        "candidate_pool_hash": candidate_hash,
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
