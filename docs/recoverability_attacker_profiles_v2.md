# Recoverability attacker profiles v2

Profiles define attacker knowledge `K` and must be reported separately.

- `medqa_calibration_pool_white_box_v2` uses decoys from the calibration split
  and does not add held-out answer options.
- `medqa_option_aware_white_box_v2` additionally knows current MedQA answer
  options. Results cannot be averaged with the calibration-pool profile.
- `medqa_masked_locator_white_box_v2` uses calibration-only decoys and receives
  a masked-source locator.

All know the domain, task type, canonical category, action, transformation
strategy/algorithm, emission status, and actual cloud request. Every result
records the resolved profile, configured candidate limit, actual candidate
count, options knowledge, split, and locator mode.
