# Recoverability split protocol v2

Calibration and held-out data are split by connected components in a bipartite
graph whose nodes are `sample_id` and `entity_group_id`. A sample–entity
occurrence is an edge. Stable SHA-256 assignment places the whole component in
one split, preventing both sample-context leakage and entity leakage.

The artifact records version, dataset hash, seed, counts, sample/entity IDs,
component assignments, and split hash; it stores no raw values. Validation
requires disjoint sample IDs, entity IDs, and components. A very large connected
component is preserved and reported rather than randomly broken apart.

Build with `scripts/build_attack_candidate_pools.py --leakage-safe-split`; the
default artifact path is `configs/recoverability_audit_split_v2.json`.
