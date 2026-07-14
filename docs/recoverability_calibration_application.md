# Applying Recoverability calibration

The v3 calibration artifact fits separate temperatures for `prior`,
`target_channel`, and `full_observation`. Application prefers a supported
per-category temperature and backs off to the channel-global temperature. Every
channel records its calibration flag, key, support, and backoff independently;
the compatibility field `calibrated` means `observation_calibrated` only.

Raw probabilities are never overwritten. Attack results retain raw and
calibrated prior, target, and observation probabilities. If raw is visible in
the actual request, observation is deterministically 1 and calibrated by
definition, while prior and target attacks still run; only the full-observation
model call is skipped.

Multiclass Brier is `0.5 * sum_j (p_j-y_j)^2`, with version
`normalized_multiclass_brier_v1` and range `[0,1]`. Older unversioned or
unnormalized artifacts are rejected. The Fast calibration builder requires
calibrated channel probabilities unless `--allow-uncalibrated` is explicitly
used, in which case the artifact is diagnostic-only.
