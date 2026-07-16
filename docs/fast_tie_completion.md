# Fast-TIE completion contract

Fast-TIE is a local, request-bound exposure surrogate. For a policy `π`, the
request builder first materializes the final minimal cloud request `Zπ` and an
emission manifest. Direct Visibility is computed at that request boundary;
Fast-TIE then combines per-unit features as

```text
e_i = max(V_i, αV·V_i + αR·R_i + αS·S_i + αI·I_i)
```

where `R_i` is the recoverability component selected for aggregation, `S_i`
is semantic preservation, and `I_i` is indirect inference. The sensitive and
avoidable components are

```text
SE_i = privacy_risk_i · e_i
AE_i = privacy_risk_i · (1 - task_dependency_i) · e_i
```

`task_dependency` is a predicted dependency degree, not a claim of strict
causal necessity.

## Request-aware Recoverability

Formal runs use `request_aware_v2` and `residual_over_direct`. The absolute
observation probability `p_obs` is retained as
`observation_recoverability`; the value entering the Fast-TIE feature is

```text
R_i = max(0, p_obs_i - D_i) / (1 - D_i + ε)
```

with the existing `residual_over_direct` implementation. Thus raw content in
the actual request gives `p_obs = 1`, while `D_i = 1` contributes no second
recoverability count. Candidate precompute has no final request and therefore
keeps `observation_probability=None`; any proxy fallback is labelled in
metadata and warnings. A local action is not treated as zero when another
mention, parent, or request-boundary artifact exposes its raw value.

## Semantic Backend

Formal semantic runs use `MiniLMSimilarityBackend` with the configured model
path, device, backend mode (`auto`, `sentence_transformers`, or
`transformers`), and local-files-only policy. The transformers mode uses
attention-mask mean pooling and avoids incompatible SentenceTransformers
Pooling configuration. Embeddings and pairwise similarities are cached for
the lifetime of one estimator. Strict mode fails on model load or encoding
failure; compatibility mode records the backend error and uses the strategy
prior explicitly. The semantic score remains `0.70 · cosine + 0.30 · prior`.

## Mention and entity aggregation

`unit_exposures` always remains mention-level diagnostic output. With
`exposure_aggregation_level="entity"`, each entity component is the maximum
over its mentions:

```text
e_g=max(e_i), r_g=max(r_i), d_g=max(d_i),
D_g=max(D_i), R_g=max(R_i), S_g=max(S_i), I_g=max(I_i)
SE_g = r_g · e_g
AE_g = r_g · (1-d_g) · e_g
```

Repeated mentions therefore contribute one entity record, not a sum or an
average. The representative mention is the maximum learnable-exposure
mention, with deterministic mention-id tie breaking. Entity Joint Exposure
uses these records and records its selected entity/representative per slot.

## Avoidable Exposure

Sensitivity weighting uses `sensitivity_risk_mass = Σr`. Avoidable weighting
uses the independent denominator
`avoidable_risk_mass = Σr(1-d)`:

```text
E_avoidable = Σ AE / Σ[r(1-d)]
```

If the avoidable risk mass is at most `ε`, the result is exactly zero; it is
not divided by `ε` to manufacture exposure.

## Joint templates

The registry resolves medical, travel, legal, finance, and general domains.
Unknown, open-ended, WildChat, and ShareGPT inputs use the conservative
general registry rather than medical templates. Medical and travel templates
are retained; legal templates cover identity/matter, party/citation,
procedural/outcome, and contract/financial linkage; finance templates cover
identity/account/status, investment profile, and organization/consumer
linkage; general templates cover direct identifiers, quasi-identifiers, and
organization identity/context. All slot categories are validated against
`CANONICAL_CATEGORIES` at module initialization.

The existing joint formula is unchanged:

```text
joint_score = template_weight · coverage · geometric_mean(positive_scores)
```

Activated templates continue to combine with noisy-or, and `lambda_joint`
is unchanged. Templates are domain priors and require later Audit-TIE attack
experiments for calibration.

## Formal runtime configuration

The shared runtime builder uses:

```text
recoverability_mode="request_aware_v2"
recoverability_total_component="residual_over_direct"
recoverability_use_actual_request=True
recoverability_use_entity_context=True
local_exposure_mode="boundary_aware"
enable_exposure_embeddings=True
exposure_aggregation_level="entity"
```

An embedding path must be supplied by CLI or environment (for example
`MSI_EMBEDDING_MODEL_PATH`); no absolute model path is hard-coded. The frozen
Fast-TIE file still owns alpha/lambda/kappa and remains compatible with old
configuration loading.

Fast-TIE does not call the Target Model, GPT-4o, or a remote API. It is not a
true attack-success probability; request-aware proxies and Joint Templates
remain heuristic components until Audit-TIE calibration is available.
