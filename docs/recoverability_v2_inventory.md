# Recoverability v2 implementation inventory

Baseline: `f9d213c` (`boundary-consistent-iu-pipeline-v1`). This inventory was recorded before request-aware Recoverability v2 changes.

## Existing fast estimator

- `te_msi/exposure/recoverability.py` exposes only `estimate_fast_recoverability(unit, allocated_unit)` and returns a scalar plus metadata.
- It assigns `LOCAL`/not-visible to `0`, `RETAIN` to `1`, and exact-preserving transforms to `1` before checking an actual cloud request.
- Other values come from a partial strategy-prior dictionary or silent action defaults (`abstract=0.15`, `obfuscate=0.35`).
- It receives no request, emission manifest, entity context, attacker profile, candidate-set information, or calibration artifact.
- `FastTIEEstimator.estimate()` calls it after Direct Visibility but passes only source and allocated units. Candidate precompute uses the same function and therefore cannot distinguish a target-channel proxy from final observation recoverability.

## Existing aggregation and schema

- `UnitExposureFeatures` has one scalar `recoverability`; the current weighted total consumes that scalar.
- Entity output is implemented only for Direct Visibility in `te_msi/exposure/entity_direct.py`.
- The action-comparison runner builds the source-reconstructed request and emission manifest, but calls Fast-TIE before passing the manifest into the estimator.
- Frozen Fast-TIE weights are validated in `te_msi/exposure/versioning.py`; Recoverability v2 must not change those weights.

## Existing audit implementation

- `te_msi/audit/recovery_attack.py` returns before scoring for `LOCAL`, `RETAIN`, and exact-preserving transforms.
- Its recovery prompt reconstructs context from visible IUs rather than using the final actual request.
- `te_msi/audit/prompt_builder.py` has prior/recovery/posterior prompts, but not explicit prior/target-channel/full-observation recovery variants.
- `te_msi/audit/candidate_pools.py` labels its pool `unified_v0`; it can include all input-row raw values and always injects the target without split provenance.
- `te_msi/audit/logprob_scorer.py` concatenates `prompt + candidate`, has no versioned continuation formatter, and exposes only uncalibrated candidate softmax probability.
- No explicit attacker-knowledge profile or recovery probability calibration module exists.

## Runtime transform strategy inventory

Static AST inspection of `te_msi/allocation/transforms.py` found 49 emitted strategies:

`accessibility_masking`, `age_bucket`, `age_patient_bucket`, `allergy_abstraction`, `allergy_masking`, `baseline_llm_abstract`, `baseline_redact_map`, `budget_bucket`, `clinical_canonicalization`, `clinical_group`, `companion_generalization`, `date_bucket`, `default_obfuscation`, `default_semantic_abstraction`, `diagnosis_semantic_abstraction`, `diagnosis_system_mapping`, `duration_abstraction`, `duration_bucketing`, `exposure_abstraction`, `gender_generalization`, `gender_semantic_abstraction`, `health_constraint_masking`, `hotel_rating_masking`, `hotel_requirement_canonicalization`, `identity_masking`, `identity_semantic_abstraction`, `imaging_abstraction`, `lab_abstraction`, `lab_value_bucketing`, `lifestyle_abstraction`, `local_only`, `location_generalization`, `medical_history_abstraction`, `medical_history_system_mapping`, `medication_abstraction`, `medication_masking`, `negated_history_abstraction`, `preference_masking`, `pregnancy_abstraction`, `preserve_negated_phrase_for_safety`, `preserve_task_goal`, `raw_content`, `severity_abstraction`, `severity_level`, `transport_need_masking`, `travel_semantic_abstraction`, `unsupported_action`, `vital_abstraction`, and `vital_value_bucketing`.

Recoverability v2 will centralize these in one registry. Unknown runtime values will be explicit warnings or errors, never silent action-level fallbacks.

## Compatibility boundary

- Keep `estimate_fast_recoverability()` as the legacy tuple wrapper.
- Default `recoverability_mode=legacy_v1` and `recoverability_total_component=legacy_proxy` preserve prior behavior.
- Add request-aware values as diagnostics; static v2 acceptance uses `diagnostic_only` so existing total weights and policy ordering are not redefined.
- Do not modify Direct Visibility, request-builder text, category aliases, GLiNER, or default search-neighbor behavior.
