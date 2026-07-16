# Request-Aware Recoverability v2

Recoverability v2 defines the second exposure indicator as `ℓ_rec = p_obs`: the probability that attacker `A`, with explicit knowledge `K`, recovers the original value after observing the actual cloud request `O_c^π`.

- `p_prior = P[A(u)=u | K]` measures the closed-set prior before seeing the target channel.
- `p_target = P[A(u)=u | T_i,K]` adds only the emitted target representation and permitted transform metadata.
- `p_obs = P[A(u)=u | O_c^π,K]` uses the final actual request. It is the v2 unit Recoverability value.

The estimator reports signed context delta, positive contextual gain, normalized gain, gain over prior, and both an absolute residual and the formal normalized `residual_over_direct = max(0, p_obs - ℓ_dir) / (1-ℓ_dir+ε)`. A raw value found in the actual request deterministically gives `p_obs=1`, including a LOCAL mention leaked by another mention or boundary error. LOCAL does not otherwise mean zero, and RETAIN does not mean one unless the raw value actually crossed the request boundary. Candidate precompute has no final request and therefore reports `p_obs=None`.

Mention scores remain independent. Entity Recoverability is the maximum available mention score for `p_prior`, `p_target`, and `p_obs`. Closed-set probabilities depend on the declared candidate set. Strategy proxies without an Audit calibration artifact are explicitly uncalibrated and must not be described as empirical attack success probabilities.

Direct Visibility and observation Recoverability overlap when the raw value is visible. `residual_over_direct` isolates Recoverability above Direct Visibility. Full-observation Recoverability may also overlap with Indirect Inference; selecting `observation_absolute` while retaining a nonzero inference weight emits a double-count warning. This release does not alter Fast-TIE alpha/lambda/kappa weights or remove Indirect Inference.
