# Calibrated Gradient-Boosting Recoverability Estimator v1 Inventory

Inventory date: 2026-07-14

## Repository baseline

- Initial HEAD: `afcb2fc` (`Record three-channel audit handoff`)
- Branch: `codex/fast-tie-direct-visibility-20260713`
- Remote relation: three commits ahead of `origin/codex/fast-tie-direct-visibility-20260713`
- Recoverability tags: `request-aware-recoverability-v2`, `recoverability-v2-audit-ready`, and `recoverability-three-channel-audit-v1`
- Tracked dirty file at inventory start: `scripts/run_recoverability_three_channel_audit.py` (progress reporting added during the preceding task)
- Untracked user/runtime state includes `outputs/`, local datasets/manifests, environment records, caches, and `scripts/evaluate_four_dataset_recoverability_v2.py`. These are preserved and are not assumed to be commit candidates.
- `git diff --check` passed at inventory start.

## Module inventory

| Module | Current implementation | Reusable part | Missing part | This round |
|---|---|---|---|---|
| Three-channel Teacher | Qwen prior, target-channel, and full-request observation attacks; same candidate-set checks; deterministic raw-visible observation | Prompt guards, candidate scorer/cache, target locator, raw and calibrated schema | Formal 16-candidate data across all four primary partitions | Reuse; add primary-partition execution wrapper and protocol checks |
| Candidate pool | `CandidatePoolBuilder` supports deterministic same-category pools and sample/entity split metadata | Candidate selection and actual count metadata | Pool restricted to teacher-calibration + student-train; online universe metadata | Add primary-split pool builder and safe universe artifact |
| Temperature calibration | Independent channel temperatures, category backoff, NLL/Brier/ECE/rank metrics, application without copying raw values | `recovery_calibration.py` and `calibrate_recovery_probabilities.py` | Dataset+category hierarchy, primary split enforcement, richer artifact metadata | Extend rather than duplicate |
| Fast hierarchical estimate | `fast_recoverability_calibration.py` loads bucket artifacts and `recoverability.py` applies request-aware hard rules/proxies | Existing boundary evidence and deterministic rules | No trained GBT, no three-channel online prediction, formal artifact absent | Retain as explicit baseline/fallback only |
| Online features | Boundary, emission, entity, action, strategy and request evidence already exist in runtime objects | Direct visibility metadata, emission manifest, entity mentions | Shared audit/runtime safe feature extractor and schema | Add `recoverability_features.py` and parity tests |
| Fast-TIE integration | `FastTIEEstimator` always invokes `estimate_fast_recoverability_v2`; modes are `legacy_v1` and `request_aware_v2` | Stable aggregation and output schemas | `learned_gbt_v1`, strict artifact loading, zero-Qwen counters | Add mode without changing exposure weights/formula |
| Student model | None | scikit-learn 1.9.0 and joblib 1.5.3 are installed in `msi` | Three pipelines, artifact metadata/hash/load API | Add HistGradientBoosting-based estimator |
| Evaluation | Three-channel acceptance and static four-dataset summaries | Protocol checks and report patterns | Student baselines, independent test, latency, integration acceptance | Add bounded train/evaluate/check scripts |

## Required inventory answers

1. **Saved three-channel fields.** Each recovery attack stores raw/calibrated prior, target and observation probabilities; ranks/top-1 flags; deterministic flags; candidate counts; candidate-set hashes; profile/model/prompt/scorer versions; calibration source/support; prompt guards; request hash; and direct-boundary metadata.
2. **Complete candidate scores/logits.** The execution path can store `metadata.variant_candidate_scores`, including per-candidate log probabilities. The latest four-dataset c4 run used `--no-include-candidate-scores`, so its score vectors are empty and it cannot fit Temperature. Earlier fake/smoke outputs are not formal Teacher data.
3. **Temperature application.** Already implemented and verified for channel/category artifacts. Raw fields remain raw and calibrated fields remain null when no valid artifact is available. The required dataset+category hierarchy and primary-partition provenance are not yet implemented.
4. **Fast hierarchical artifact.** Loader and bucket implementation exist. No verified formal artifact backed by calibrated 16-candidate four-dataset Teacher labels exists.
5. **Online feature extractor.** Not implemented. Runtime evidence exists but is not exposed through a versioned, leakage-safe shared feature schema.
6. **sklearn dependency.** Available in the `msi` environment: scikit-learn 1.9.0 and joblib 1.5.3. No new tree-library dependency is needed.
7. **Recoverability modes.** `legacy_v1` and `request_aware_v2` only. `learned_gbt_v1` is absent.
8. **Fast-TIE call path.** `FastTIEEstimator.estimate()` computes direct visibility, calls `estimate_fast_recoverability_v2()` for every IU, then selects request-aware observation or legacy proxy according to configuration.
9. **Possible silent fallback.** Request-aware mode currently substitutes `legacy_proxy` when observation is unavailable; unknown strategy policy can use `legacy_fallback`; hierarchical lookup can back off to strategy/global values. Learned mode must default to a clear error instead.
10. **Dataset identifiers.** Normalized sample IDs use `medqa_...`, `casehold_...`, `sharegpt_...`, and `wildchat_...` prefixes. Dataset labels are also present in prepared benchmark rows.
11. **Dataset paths/loaders.** Source files are under `/home/shenchenxi/Operationalize-Data-Minimization/Prefiltered datasets/` (`medQA.jsonl`, `casehold.jsonl`, `ShareGPT.jsonl`, `wildchat.jsonl`). Prepared local input is `data/operationalize_dm_four.jsonl`; policy rows are generated by `scripts/run_operationalize_dm_benchmark.py` and currently stored at `outputs/operationalize_dm_four_benchmark/policy_results.jsonl`.
12. **Real Qwen configuration.** Latest run configuration uses `/home/shenchenxi/models/Qwen2.5-7B-Instruct`, BF16 CUDA, `medqa_calibration_pool_white_box_v3`, `request_only`, prompt `recoverability_three_channel_prompt_v3`, scorer `candidate_logprob_v2`, and no cloud API. The latest complete run used four candidates, not the formal sixteen.
13. **Why MedQA heldout is empty.** The existing sample-and-entity connected-component split assigns whole connected components. Shared entity identifiers create large components; deterministic component assignment placed all MedQA samples in calibration. The artifact has 503 calibration and 30 heldout samples, with zero MedQA heldout.
14. **Are current results sufficient for calibrated labels?** No. The latest real run has c4 target probabilities but intentionally omitted complete score vectors. Temperature cannot be recovered from target probabilities alone, and the formal v1 protocol requires c16 plus a four-way primary split.

## Reuse decisions

- Reuse the existing candidate scorer, attack cache, prompt guards, three-channel attack result and deterministic request-boundary logic.
- Extend the existing temperature module; do not create a parallel probability-calibration implementation.
- Keep the current entity-disjoint split as a stress test only.
- Keep legacy/hierarchical methods as named baselines or explicit fallbacks; learned mode will not silently invoke them.
- Do not modify Direct Visibility, Request Builder, emission semantics, parser/entity grouping, or Fast-TIE weights.

## Completion status at inventory

`Calibrated Gradient-Boosting Recoverability Estimator v1` is **not implemented** at this point. The only verified real artifact is the c4 offline Teacher measurement, which is unsuitable as the formal calibrated Student training source.
