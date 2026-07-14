# Recoverability calibration

`calibrate_recovery_probabilities.py` fits a positive temperature on calibration rows only by minimizing candidate NLL, then reports held-out top-1/top-5 accuracy, MRR, NLL, multiclass Brier score, ECE, and reliability bins for prior, target-channel, and full-observation prompts. The artifact stores versions, hashes, support, and metrics but no raw target values.

`build_fast_recoverability_calibration.py` converts Audit outputs into Beta-smoothed hierarchical buckets. Lookup order is category+strategy+action+emission, category+strategy+action, category+action, action, then global. Buckets below `min_support` back off. With no supported match, Fast-TIE uses an explicitly uncalibrated strategy proxy.
