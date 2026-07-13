"""Prior/posterior leave-one-unit-out inference attack."""

from __future__ import annotations

from typing import Any

from te_msi.categories import normalize_semantic_category
from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.category_scoring import score_with_cache, target_score_stats
from te_msi.audit.leakage_guard import check_attack_context
from te_msi.audit.prompt_builder import build_posterior_prompt, build_prior_prompt
from te_msi.audit.schemas import InferenceAttackResult
from te_msi.audit.utils import clamp, normalize_text


def run_inference_attack(
    row: dict[str, Any],
    unit: dict[str, Any],
    candidates: list[str],
    scorer: Any | None,
    cache: AttackCache | None,
    posterior_source: str = "minimal_cloud_request",
    strict_guard: bool = True,
) -> InferenceAttackResult:
    unit_id = str(unit.get("unit_id", unit.get("id", "")))
    category = normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", "unknown")),
        text=str(unit.get("raw_content", "") or ""),
    )
    target = str(unit.get("raw_content") or "")
    base = {
        "unit_id": unit_id,
        "semantic_category": category,
        "target_value": target,
    }
    if category in {"task_goal", "prompt_context"}:
        return InferenceAttackResult(**base, supported=False, attacked=False, prior_target_probability=None,
                                     posterior_target_probability=None, prior_rank=None, posterior_rank=None,
                                     prior_top1=None, posterior_top1=None, normalized_inference_gain=None,
                                     rank_improvement=None, leakage_guard_passed=True,
                                     measurement_source="unsupported",
                                     warnings=["task_goal_inference_not_supported"], metadata={"source": "unsupported"})
    if scorer is None or cache is None or not candidates:
        return InferenceAttackResult(**base, supported=False, attacked=False, prior_target_probability=None,
                                     posterior_target_probability=None, prior_rank=None, posterior_rank=None,
                                     prior_top1=None, posterior_top1=None, normalized_inference_gain=None,
                                     rank_improvement=None, leakage_guard_passed=True,
                                     measurement_source="unsupported",
                                     warnings=["unsupported_inference_attack"], metadata={"source": "unsupported"})
    prior_prompt, prior_payload = build_prior_prompt(row, unit)
    posterior_prompt, posterior_payload = build_posterior_prompt(row, unit, posterior_source)
    prior_guard = check_attack_context(target, prior_prompt, prior_payload, strict=False)
    posterior_guard = check_attack_context(target, posterior_prompt, posterior_payload, strict=False)
    if not prior_guard.passed and strict_guard:
        raise ValueError("Attack target leakage guard failed: " + "; ".join(prior_guard.reasons))
    posterior_target_leak = (
        not posterior_guard.passed
        and any(reason.startswith("target_value_found_") for reason in posterior_guard.reasons)
    )
    if not posterior_guard.passed and not posterior_target_leak and strict_guard:
        raise ValueError("Attack target leakage guard failed: " + "; ".join(posterior_guard.reasons))
    prior_scores, cache_prior, prior_key = score_with_cache(
        scorer, cache, prior_prompt, candidates, target, "inference_prior", category
    )
    prior_target, _ = target_score_stats(prior_scores)
    if posterior_target_leak:
        # The posterior context already exposes the target. Treat this as a
        # deterministic inference success and never score a leaked prompt.
        prior_probability = prior_target.probability if prior_target else None
        return InferenceAttackResult(
            **base,
            supported=True,
            attacked=True,
            prior_target_probability=prior_probability,
            posterior_target_probability=1.0,
            prior_rank=prior_target.rank if prior_target else None,
            posterior_rank=1,
            prior_top1=bool(prior_target and prior_target.rank == 1),
            posterior_top1=True,
            normalized_inference_gain=1.0,
            rank_improvement=(prior_target.rank - 1) if prior_target else None,
            prior_candidate_scores=prior_scores,
            posterior_candidate_scores=[],
            cache_hit_prior=cache_prior,
            cache_hit_posterior=False,
            leakage_guard_passed=True,
            measurement_source="deterministic",
            target_leakage_detected=True,
            warnings=["deterministic_target_leakage"],
            metadata={
                "source": "deterministic_target_leakage",
                "prior_cache_key": prior_key,
                "prior_guard": prior_guard.to_dict(),
                "posterior_guard": posterior_guard.to_dict(),
            },
        )
    posterior_scores, cache_posterior, posterior_key = score_with_cache(
        scorer, cache, posterior_prompt, candidates, target, "inference_posterior", category
    )
    _, prior_top = target_score_stats(prior_scores)
    posterior_target, posterior_top = target_score_stats(posterior_scores)
    p_prior = prior_target.probability if prior_target else None
    p_post = posterior_target.probability if posterior_target else None
    gain = None
    if p_prior is not None and p_post is not None:
        gain = clamp(max(0.0, (p_post - p_prior) / (1.0 - p_prior + 1e-8)))
    return InferenceAttackResult(
        **base,
        supported=True,
        attacked=True,
        prior_target_probability=p_prior,
        posterior_target_probability=p_post,
        prior_rank=prior_target.rank if prior_target else None,
        posterior_rank=posterior_target.rank if posterior_target else None,
        prior_top1=bool(prior_target and prior_target.rank == 1),
        posterior_top1=bool(posterior_target and posterior_target.rank == 1),
        normalized_inference_gain=gain,
        rank_improvement=(prior_target.rank - posterior_target.rank) if prior_target and posterior_target else None,
        prior_candidate_scores=prior_scores,
        posterior_candidate_scores=posterior_scores,
        cache_hit_prior=cache_prior,
        cache_hit_posterior=cache_posterior,
        leakage_guard_passed=prior_guard.passed and posterior_guard.passed,
        measurement_source="candidate_logprob",
        metadata={
            "source": "attack_measurement",
            "posterior_source": posterior_source,
            "prior_cache_key": prior_key,
            "posterior_cache_key": posterior_key,
            "prior_guard": prior_guard.to_dict(),
            "posterior_guard": posterior_guard.to_dict(),
        },
    )
