# Recoverability v2 audit smoke protocol

Run only 10–20 held-out samples with a local model and no cloud API. Start with
the calibration-pool profile, request-only locator, and 16 candidates; repeat the
same samples/candidates with the masked-locator profile. Verify nonempty sets,
target inclusion, prompt guards, raw-visible deterministic observations,
prior/target execution, full-observation skipping, cache isolation, and resolved
profile/split/count metadata.

Candidate sensitivity (`N=4,8,16,32`) follows only after the first smoke passes.
Calibration smoke must retain raw/calibrated values and report NLL, normalized
Brier, ECE, top-k, MRR, support, and backoff. It validates plumbing only: its
small support is not suitable for final paper results or a production Fast
proxy artifact.

If CUDA or a configured local model is unavailable, do not download a model or
change the environment. Record the blocker and preserve a manual command instead.
