# Category normalization v1

Category normalization v1 defines one English semantic-category boundary for
TE-MSI. Its stable version is `category_normalizer_v1`; the authoritative
vocabulary and aliases live only in `te_msi/categories/canonical.py`.

The model separates three concepts:

- **Original category** is the parser/provider label retained for local audit.
- **Canonical category** is the stable token consumed by Policy, Transform,
  Fast-TIE, Audit-TIE, dependency, baseline, and pipeline code.
- **Display label** is presentation text and is not used for routing.

The current vocabulary contains 102 canonical categories and 112 English
aliases. Chinese aliases and Chinese text heuristics are intentionally not part
of v1. Provider-specific maps, such as the GLiNER request-label table, may stay
next to a provider but their outputs must pass through
`normalize_semantic_category()`.

## Normalization contract

`normalize_category_token()` performs formatting only: enum extraction,
trimming, lowercasing, acronym-safe CamelCase splitting, and conversion of
spaces, hyphens, slashes, and dots to underscores. Semantic aliases are then
resolved by `normalize_semantic_category()`.

Unknown labels become `unknown` in the default mode and never propagate as raw
downstream categories. Strict mode raises a contextual `ValueError`. The only
text disambiguation is deterministic English logic, such as recognizing an
explicit hospital term in a location label.

Normalization is idempotent. The first Information Unit normalization records
`metadata.original_semantic_category` and a single
`metadata.category_normalization` record. Defensive later calls update the
canonical confirmation without replacing the original provider label or
nesting audit records.

The summary API reports canonical and alias counts, unknown rate, original,
normalized-token and canonical distributions, plus bounded unknown examples.
Pipeline and search metadata reuse this summary. Their default unknown-rate
limit is 1%; default mode warns while strict mode may fail.

Parser exits are the primary insertion point. Policy, Transform, Fast-TIE,
Audit-TIE, baseline adapters and cloud-observation construction also normalize
defensively. Category audit metadata remains local: cloud observations and
requests contain only canonical display categories and transformed content,
never `original_semantic_category` or normalization records.
