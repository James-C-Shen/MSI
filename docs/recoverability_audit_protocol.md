# Recoverability audit protocol

For each target, the audit scores one identical candidate set under three prompts:

1. `prior`: domain, task type, category, and K-permitted action/strategy only.
2. `target_channel`: actual emission status and emitted transformed target representation, without other IU text.
3. `full_observation`: the final `minimal_cloud_request`, plus a safe locator containing mention/entity IDs, category, emission status, and request span.

Prompts are checked before candidate continuation is appended. Raw target text is forbidden unless it already occurs in the actual request or actual emitted target; that case is recorded as deterministic observation and model scoring is skipped. Candidate logits are teacher-forced with a versioned leading-space continuation. Results are explicitly named closed-set probabilities and retain prompt, candidate-set, scorer, and attacker-profile provenance.

Candidate pools use stable Entity splits. Only calibration entities produce decoys; held-out targets can be injected and are marked. Candidate-set sizes 4, 8, 16, and 32 support sensitivity analysis.
