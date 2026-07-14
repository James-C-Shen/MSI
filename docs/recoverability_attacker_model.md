# Recoverability attacker knowledge

`AttackerKnowledgeProfile` makes `K` serializable. The default `medqa_closed_set_white_box_v1` knows the domain, task type, canonical category, target action/strategy, transform algorithm, and emission status. It sees the actual cloud request and permitted request metadata, but never receives local raw values as metadata.

The profile is a closed-set white-box evaluator. Decoys come only from the calibration split, the held-out target may be injected solely for evaluation, and the candidate count is recorded. Audit results include profile ID/version and a concrete knowledge summary instead of a generic model-backend label.
