# Recoverability v2 consistency semantics

Recoverability keeps three distinct quantities: `p_prior = P[A(u_i)=u_i|K]`,
`p_target = P[A(u_i)=u_i|T_i,K]`, and
`p_obs = P[A(u_i)=u_i|O_c^π,K]`. The formal exposure metric is `p_obs`.

`T_i` contains only evidence emitted by the current mention. A duplicate mention,
visible parent, answer option, or instruction can make `p_obs=1`, but cannot make
the current mention's `p_target=1`. Observation exactness reuses the boundary
evidence produced by Direct Visibility; Recoverability does not maintain a second
substring policy.

`max_candidates` is an attack budget, not an observed candidate-set size. In
static mode, `1/max_candidates` is reported only as `prior_proxy`; formal
`p_prior` remains unavailable. A closed-set prior exists only when
`actual_candidate_count` is known or a valid calibration artifact supplies it.

For request-aware LOCAL units, nominal action does not exempt actual leakage.
Boundary-aware aggregation is `max(direct, indirect, selected recoverability)`;
the selected Recoverability term is zero in `diagnostic_only` mode. Legacy mode
retains its historical indirect-only LOCAL rule.

The signed fields preserve direction, while gain fields take the positive part.
`absolute_residual_over_direct` is retained for diagnostics, while the formal
`residual_over_direct` component is the normalized residual
`max(0,p_obs-D)/(1-D+ε)`. A `copied_target_proxy` explicitly means full
observation context was not modeled.
