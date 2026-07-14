# Recoverability three-channel audit report

## 1. Git baseline and scope

- Initial HEAD: `b4bf94a` (`Harden recoverability v2 semantics and audit calibration flow`)
- Branch: `codex/fast-tie-direct-visibility-20260713`
- Existing stable tags were inspected and left unchanged: `boundary-consistent-iu-pipeline-v1`, `request-aware-recoverability-v2`, `recoverability-v2-audit-ready`.
- No cloud API was called. No model, dependency, dataset, or existing output was deleted.
- Implementation commit: `3884000` (`Add calibrated three-channel recoverability audit`).
- Tag: `recoverability-three-channel-audit-v1` points to the implementation commit.
- The report amendment itself is a small follow-up documentation commit; neither commit has been pushed.

## 2. What was implemented

The existing v2 path was extended rather than replaced:

- v3 attacker profiles: calibration-pool, option-aware, and masked-locator;
- canonical candidate-set construction, duplicate normalization, target injection provenance, actual candidate count, and cross-channel candidate-set hash;
- sample/entity connected-component split hashes and validation;
- raw-free target locator validation and complete-value matching to avoid substring false positives;
- versioned Prior, Target-Channel, and Full-Observation prompt checks;
- Full Observation validation against the exact `minimal_cloud_request`;
- cache-key isolation by model revision, profile, locator, channel, prompt, candidate set, scorer version, dtype, and temperature;
- explicit raw and calibrated closed-set probability fields;
- independent Prior/Target/Observation temperature calibration with NLL, Top-k, MRR, normalized multiclass Brier, ECE, and reliability bins;
- calibration application that leaves raw scores intact and leaves calibrated fields null when no compatible artifact exists;
- v3 Fast Recoverability artifact validation while preserving diagnostic-only integration boundaries;
- `scripts/run_recoverability_three_channel_audit.py` and `scripts/check_recoverability_three_channel.py`;
- expanded protocol, calibration, prompt, locator, split, candidate, CLI, and Fast artifact tests.

Inventory: [`recoverability_three_channel_inventory.md`](recoverability_three_channel_inventory.md).

## 3. Formal definition

For a target value and fixed Candidate Set (C_i):

- `p_prior` uses only attacker knowledge (K);
- `p_target` adds only the current mention's target-channel evidence;
- `p_obs` uses the actual final cloud request and safe target locator;
- formal Recoverability is calibrated observation probability, `ℓ_rec = calibrated_observation_closed_set_probability`.

These are closed-set probabilities. The correct answer is guaranteed to be in (C_i), so the values depend on candidate construction, candidate count, attacker profile, model, prompt, locator, and calibration split. They are not open-world probabilities over all possible strings.

Raw-visible observations are deterministic `p_obs = 1`, but Prior and Target attacks are still executed whenever the scorer is available. Signed and non-negative/normalized target, contextual, and system gains are retained; no monotonicity assumption is imposed.

## 4. Candidate and split protocol

Each channel receives the same canonical candidate sequence and candidate-set hash. Target injection is explicit through `target_injected_for_evaluation`, `target_was_in_pool_before_injection`, and `target_injection_reason`. `actual_candidate_count` is reported separately from `configured_max_candidates`.

The split uses sample/entity connected components. The smoke split validation passed with zero sample, entity, or component leakage. Public split metadata contains IDs/hashes and no raw target values.

## 5. Smoke and calibration results

The source smoke benchmark used 12 samples across CaseHOLD, MedQA, ShareGPT, and WildChat, 7 policies, and 84 policy rows. The deterministic fake scorer was used only to validate plumbing because the real GPU was unavailable.

Protocol smoke:

- 77 policy rows completed;
- 469 target units;
- raw Prior/Target/Observation coverage: 100%;
- deterministic observations: 127;
- prompt guards: 1,217 passed, 0 failed;
- candidate-set hash mismatches: 0;
- strict acceptance: PASS.

Calibration smoke:

- 21 held-out target units;
- three independent temperatures fitted and applied;
- raw and calibrated fields both retained;
- calibrated acceptance: PASS;
- normalized Brier, ECE, NLL, Top-k, MRR, and reliability files generated.

These fake-scorer numbers are engineering checks only. They must not be reported as attack-model accuracy or final privacy probabilities.

## 6. Real-model environment

The requested local attacker model exists at `/home/shenchenxi/models/Qwen2.5-7B-Instruct`. The current environment reports `torch 2.12.1+cu130`, but `torch.cuda.is_available()` is `False`, device count is `0`, and CUDA initialization reports driver error 304. The real local attack was therefore blocked and no CPU fallback was attempted for the 7B model. The blocker is recorded in the smoke environment output.

## 7. Tests

- Full regression: **612 passed, 25 skipped, 45 warnings, 8 subtests passed** in 59.06 seconds.
- New/Recoverability-focused protocol tests: **35 passed**.
- Boundary/Direct/Search/Category regression: **122 passed**.
- Existing warnings are the known CUDA initialization warning, simulated GLiNER fallback, legacy category fixtures, and invalid JSONL fixture warning. No new test failure was introduced.

## 8. Output locations

The local raw/output directories are intentionally untracked and must not be committed:

- `outputs/recoverability_three_channel_smoke_fake_v3/`
- `outputs/recoverability_three_channel_smoke_fake_heldout/`
- `outputs/recoverability_three_channel_calibration_smoke/`
- `outputs/recoverability_three_channel_smoke_benchmark/` (real-model blocker record)

## 9. Not yet a formal paper result

- Real local model scoring is pending GPU/driver availability.
- Real candidate-count sensitivity at N=4/8/16/32 is not claimed.
- Real profile and locator ablations are not claimed.
- The fake calibration support is too small and synthetic for final probability claims.
- Fast-TIE weights and the Recoverability/Indirect-Inference total formula remain unchanged; calibrated Recoverability is diagnostic-only.
- Utility was not evaluated in this audit; the source benchmark was dry-run.
