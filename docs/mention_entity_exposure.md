# Mention and entity exposure

Boundary-Consistent IU Pipeline v1 distinguishes a textual mention from the entity it denotes.

1. One entity may have multiple mentions.
2. Each mention keeps its own `unit_id`, receives `mention_id` (defaulting to `unit_id`), and independently receives an Action.
3. This version uses scheme B: actions are mention-level; entity Direct Visibility is the maximum mention Direct Visibility.
4. For entity E, `V_E = max_i V_i` over all mentions in E.
5. If any mention is exposed, the entity is exposed.
6. Fast-TIE supports explicit `mention` and `entity` total aggregation levels. The formal runtime uses `entity`; legacy `FastTIEConfig()` defaults remain `mention` for old analyses.
7. Entity output contains the complete Direct, Recoverability, Semantic, Indirect, Learnable, Sensitive, and Avoidable components; mention output remains the diagnostic source.
8. Different mentions in one entity may legally use different Actions. Such cases are recorded as `entity_action_conflicts`, not treated as policy errors.
9. Entity privacy risk and task dependency currently use `max`, never `sum`.
10. Grouping is conservative: canonical category plus normalized exact raw value. It does not use embeddings, aliases between different strings, or drug synonym linking.

`repeated_mention_ratio = (mention_count - entity_count) / mention_count` describes structural redundancy only. It must not be interpreted as the percentage by which exposure is overestimated. Exposure difference is reported separately as `mention_entity_direct_delta`.

`exposure_aggregation_level="entity"` uses max aggregation over entity groups for sensitivity-weighted, avoidable, and Joint Exposure components. Metadata includes mention/entity totals and deltas.

Entity IDs are deterministic SHA-256 identifiers over `canonical_category + "\0" + normalized_raw`, truncated to twelve hexadecimal characters. Ambiguous category words such as `hospital` receive mention-specific groups to avoid false linking.
