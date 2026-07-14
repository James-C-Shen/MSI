# Recoverability v2 consistency inventory

Baseline: `608103c` (`request-aware-recoverability-v2`). The worktree contained only pre-existing untracked data, outputs, environment records, and caches.

| Problem | File/function | Current behavior at baseline | Risk | Planned change |
|---|---|---|---|---|
| LOCAL total bypass | `exposure.fast_tie.combine_unit_exposure`, `audit.audit_tie.estimate` | LOCAL returns indirect-only; Audit uses attack inference only | Actual request leak with Direct=1 can have low learnable exposure | Add legacy/boundary-aware mode and diagnostics |
| Unsafe bool parsing | `FastTIEEstimator.estimate`, candidate precompute | Uses `bool(value)` for `visible_to_cloud` | Strings such as `"false"` become true | Reuse `parse_bool` |
| Action normalization | `FastTIEEstimator.estimate`, precompute, Audit | Fast path uses ad-hoc string conversion; unknown becomes LOCAL | Unknown actions receive LOCAL semantics | Reuse `normalize_action`; preserve `unknown` and fail strict acceptance |
| Candidate maximum confused with actual set | `_candidate_pool_size`, attacker profile | `max_candidates=16` is exposed as `candidate_pool_size` | Static `p_prior=1/16` is mislabeled formal closed-set probability | Separate configured proxy from actual count |
| Target attribution | `estimate_fast_recoverability_v2` | Exact target checks raw anywhere in whole request | Another mention/instruction/options can incorrectly make `p_target=1` | Inspect current mention emitted text/request span only |
| Boundary evidence divergence | Recoverability estimator | Uses independent normalized substring check | Direct and Recoverability can disagree on punctuation/generic/numeric cases | Pass Direct metadata as shared evidence |
| Delta semantics | `RecoverabilityEstimate` | `recovery_gain_over_prior` is signed; only one residual exists | Field names do not match documented positive-gain semantics | Add signed prior delta and absolute/normalized residual fields |
| Calibration provenance | `RecoverabilityEstimate` | One aggregate `calibrated` flag/support/key | Prior can be calibrated while final observation is not | Add channel-specific flags, keys, supports, and backoff |
| Brier range | `audit.recovery_calibration.closed_set_metrics` | Uses unnormalized multiclass sum | Values can approach 2 while validators assume [0,1] | Multiply by 0.5 and version the definition |
| CLI propagation | `run_recoverability_audit.py`, `run_audit_tie.py` | Wrapper accepts profile/split but does not pass them; run config cannot prove resolution | Requested attacker K is silently ignored | Add validated CLI arguments and resolved metadata |
| Split leakage | `CandidatePoolBuilder.build_split` | Hashes each entity independently | One sample containing multiple entities can cross splits | Split connected sample/entity components |
| Attacker profiles | `attacker_knowledge.py` | One v1 profile; no explicit option/locator knowledge | Different K assumptions can be mixed | Add calibration-pool, option-aware, and masked-locator v2 profiles |
| Deterministic raw-visible attack | `run_recovery_attack` | Returns immediately with `p_obs=1` | Prior and target channels are not measured | Score prior/target; skip only full-observation model call |
| Hidden target locator | `prompt_builder.py` | IDs/category only; no locator mode | Multiple same-category hidden IUs are ambiguous | Add request-only and masked-source locators |
| Calibration application | Audit result path | Calibration artifact is fitted but never applied | Raw softmax is emitted as final probability | Preserve raw probabilities and apply channel temperature |
| Fast artifact source | `build_fast_recoverability_calibration.py` | Reads raw probability fields without requiring calibration | Uncalibrated attacks can produce a seemingly formal artifact | Require calibrated fields unless explicitly allowed |

Already fixed before this round: candidate precompute reports `p_obs=None`; all 49 runtime strategies are registered; Entity Recoverability is max over mentions; scorer prompt/continuation/cache versions are isolated; target-channel prompt uses the current manifest emitted representation; Direct Visibility and Boundary v1 strict checks pass.
