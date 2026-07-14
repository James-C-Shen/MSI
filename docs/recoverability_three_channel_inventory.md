# Recoverability three-channel inventory

Inventory baseline: `b4bf94a` (`Harden recoverability v2 semantics and audit calibration flow`), branch `codex/fast-tie-direct-visibility-20260713`.

The existing Recoverability v2 implementation already contains a substantial local closed-set attack path. The main gap is that several v2 pieces still use compatibility names, do not preserve all requested provenance fields, or silently fall back to raw probabilities. This inventory is the implementation boundary for the three-channel audit work.

| Module | Current behavior | Reusable? | Problem | This round |
|---|---|---:|---|---|
| `te_msi/audit/recovery_attack.py` | Runs prior, target-channel, and full-observation variants when a scorer is available | Yes | Result fields mix selected and raw probabilities; derived deltas and full audit provenance are incomplete | Preserve three raw channels, add explicit calibrated fields and gains |
| `te_msi/audit/prompt_builder.py` | Has three variants and uses manifest text for target channel | Partly | Prior/target prompt policy is not strict enough about profile knowledge; full prompt does not validate request hash | Add versioned builders and channel isolation validators |
| `te_msi/audit/target_locator.py` | Supports `request_only` and `masked_source` | Yes | No public no-raw validation; overlapping sensitive spans are only conservatively replaced | Add `validate_target_locator_no_raw_leak` and explicit failure metadata |
| `te_msi/audit/attacker_knowledge.py` | Has v1/v2 compatibility and three v2-like profiles | Partly | Required v3 profile IDs and option/request/locator knowledge are not fully explicit | Add v3 profiles while retaining compatibility aliases |
| `te_msi/audit/candidate_pools.py` | Same-category pools, target injection, sample/entity split support | Partly | Pool metadata uses `unified_v0` in the base path; hard-negative/source provenance and actual-count contract are incomplete | Add versioned candidate protocol, dedupe/hash/provenance helpers |
| `te_msi/audit/recovery_split.py` | Connected components over samples and entity groups | Yes | Artifact includes raw IDs and no separate hash-only public artifact | Add hash-only export/validation and leakage summary |
| `te_msi/audit/logprob_scorer.py` | Teacher-forced scores with leading-space continuation and mean logprob | Yes | Cache/scorer metadata does not include all requested model/tokenizer/dtype/version fields | Add scorer version metadata and explicit scoring mode |
| `te_msi/audit/category_scoring.py` | Caches candidate scores and stores candidate list | Partly | Cache key omits locator, channel, temperature, dtype, and candidate-set version | Expand cache key and cache diagnostics |
| `te_msi/audit/recovery_calibration.py` | Independent channel temperatures, NLL/Brier/ECE/MRR/top-k | Yes | Application returns a compatibility raw value in `calibrated_probability` when uncalibrated; artifact schema lacks reliability files and full provenance | Make uncalibrated calibrated fields null and add artifact/metric helpers |
| `te_msi/audit/schemas.py` | Stores candidate scores and many v2 attack fields | Partly | Missing explicit raw/calibrated closed-set names, candidate hash, prompt hashes per channel, locator/profile provenance | Extend schema compatibly |
| `te_msi/audit/audit_tie.py` | Integrates recovery attack into Audit-TIE and supports profiles/splits/counts | Partly | Candidate metadata is not carried into every attack result; option-aware behavior is diagnosis-specific | Add protocol metadata and strict candidate identity checks |
| `scripts/run_audit_tie.py` | Runs bounded local recovery/inference attacks | Partly | CLI does not expose locator/categories/strategies/device resolution metadata completely | Add dedicated three-channel CLI rather than overloading legacy entrypoint |
| `scripts/run_recoverability_audit.py` | Wrapper propagates profile, split and candidate count | Yes | Compatibility defaults are v1/v2 names | Keep wrapper and route new v3 CLI through shared implementation |
| `scripts/calibrate_recovery_probabilities.py` | Fits calibration from precomputed variant rows | Partly | Input contract is loose and no held-out/calibration leakage validation is performed | Validate variants, profile, candidate hash and calibrated application |
| `scripts/build_fast_recoverability_calibration.py` | Requires calibrated channel fields unless explicitly overridden | Yes | Uses legacy field names and does not validate artifact version/model/profile fully | Prefer new calibrated closed-set fields and preserve diagnostic-only mode |
| `te_msi/exposure/recoverability.py` | Static/request-aware Fast-TIE fallback and boundary semantics | Yes | Must remain diagnostic-only for this round | Do not change formula; only consume formal calibrated artifact through explicit integration boundary |
| Existing recovery tests | 36 targeted tests currently pass | Yes | New protocol requirements are not all covered | Add isolated candidate/prompt/scorer/calibration/CLI tests |

## Inventory answers

1. Three prompt variants already exist and are called by `run_recovery_attack`.
2. The same `effective_candidates` list is passed to all variants, but candidate-set hash/equality is not yet a first-class result invariant.
3. Full Observation uses `row["minimal_cloud_request"]`; it does not rebuild the visible-unit list. A request hash assertion is still needed.
4. Target prompts use the current mention's emitted text, but locator and profile validation need to prove that other mentions cannot enter the target channel.
5. Raw-visible targets currently skip only the full-observation model call; prior and target calls are retained when scorer/cache are available. This is already implemented and verified by the existing deterministic-observation test.
6. The scorer saves every candidate's total logprob, mean token logprob, token count, raw softmax probability, rank, and target flag. This is already implemented and verified.
7. Calibration artifacts are applied by `run_recovery_attack`, but the uncalibrated compatibility value must not be exposed as a calibrated field.
8. Calibrated probability is not yet consistently separated from the selected fallback probability in every schema/path.
9. Leakage-safe candidate pools and connected sample/entity splits exist, but provenance and hash validation need strengthening.
10. The split is sample/entity connected-component based; a public hash-only artifact and explicit validation output are still needed.
11. Option-aware and calibration-pool profiles exist separately, but required v3 IDs and per-profile calibration isolation are still needed.
12. Actual candidate count is recorded in the current attack result, but the configured maximum and candidate-set hash need to be asserted together.
13. Cache keys include prompt/profile/candidate information, but do not yet include the complete requested channel/locator/model revision/dtype/version tuple.
14. Brier is already normalized as `normalized_multiclass_brier_v1` with the 0.5 factor. This is already implemented and verified.
15. The Fast calibration builder prefers calibrated fields and rejects missing calibration by default; it needs the new field aliases and stronger artifact validation.

## Scope boundary

This round must not modify Direct Visibility, Request Builder semantics, parser/category/entity grouping, Fast-TIE weights, or any existing stable tag. No cloud API, model download, dataset deletion, output deletion, or force push is permitted.
