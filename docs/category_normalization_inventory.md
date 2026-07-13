# Category normalization inventory

Inventory date: 2026-07-13. This inventory was produced before the category
normalization v1 cleanup. It distinguishes semantic categories from transform
strategies and records compatibility aliases without treating them as separate
normalizers.

| File | Symbol/function | Purpose | Categories or aliases | Duplicate? | Treatment |
|---|---|---|---:|---|---|
| `te_msi/categories/canonical.py` | `CANONICAL_CATEGORIES` | Authoritative semantic vocabulary | 101 | No | Keep as the sole canonical set; add valid categories found by inventory |
| `te_msi/categories/canonical.py` | `CATEGORY_ALIASES` | Authoritative English alias mapping | 111 | No | Keep as the sole global alias source and validate normalized keys/targets |
| `te_msi/parser/gliner_extractor.py` | `DEFAULT_IU_LABELS` | Provider request labels | 25 | Provider-specific | Keep local; normalize every returned provider label through the public API |
| `te_msi/parser/gliner_extractor.py` | `GLINER_CATEGORY_MAP` | Historical compatibility name | 111 | Yes, shared object | Replace with the 25-label provider-specific map; pass every result through the public normalizer |
| `te_msi/parser/rule_parser.py` | `CANONICAL_CATEGORY_MAP` | Historical parser compatibility name | 111 | Yes, shared object | Retain import compatibility; parser exit remains the canonical boundary |
| `te_msi/dependency/category_normalizer.py` | three normalization maps | Historical dependency imports | 111 each | Yes, shared object | Keep thin aliases and `normalize_iu_category()` wrapper only |
| `te_msi/baseline/operationalize_dm.py` | `CATEGORY_MAP` | Historical dataset adapter import | 111 | Yes, shared object | Keep deprecated shared alias; provider values then use public normalizer |
| `te_msi/allocation/policy_library.py` | identity/context sets and `_category()` | Policy branching | 7 / 3 | Canonical subsets | Keep; validate all members against the public canonical set |
| `te_msi/allocation/transforms.py` | identity/travel tables and category branches | Category-specific transforms | 7 identity, 19 travel plus medical branches | Canonical subsets | Keep transformation semantics unchanged; validate branch categories |
| `te_msi/exposure/direct_visibility.py` | structured/numeric category sets | Partial-coverage category logic | 12 unique | Canonical subsets | Audit only; do not change v2 scoring or priors |
| `te_msi/exposure/recoverability.py` | `RECOVERABILITY_PRIORS` | Strategy-based recovery fallback | 23 strategies | Not categories | Audit only; do not modify formula or priors |
| `te_msi/exposure/semantic_preservation.py` | `SEMANTIC_STRATEGY_PRIORS` | Strategy preservation fallback | 21 strategies | Not categories | Audit only; do not modify formula or priors |
| `te_msi/exposure/indirect_inference.py` | medical/travel graphs | Canonical source/target graph | 23 categories | No | Validate endpoints only; do not change edge weights |
| `te_msi/exposure/joint_exposure.py` | medical/travel templates | Canonical template slots | 23 categories | No | Validate slots only; do not change weights |
| `te_msi/audit/` | task-goal sets, candidate decoys, category normalization calls | Audit candidate and attack routing | 14 decoy keys | One issue | Replace non-canonical decoy key `time`; retain public normalization calls |
| `te_msi/privacy/privacy_risk.py` | domain prior maps | Category risk lookup | domain subsets | Canonical subsets | Validate only; scoring is outside this cleanup |
| `te_msi/baseline/operationalize_dm.py` | upstream PII labels | Dataset-provider input | data dependent | Provider-specific | Preserve original label metadata and normalize before downstream use |
| `te_msi/pipeline/`, `fast_tie.py`, `audit_tie.py` | normalization summaries | Pipeline and estimator audit metadata | n/a | Shared API | Reuse the public summary and never place audit metadata in cloud content |

## Findings

- No conflicting global aliases were found: every current alias target belongs
  to the canonical set, all alias keys are already normalized tokens, and no
  alias key shadows a canonical category.
- The apparent duplicate maps in dependency, rule-parser, GLiNER, and baseline
  code reference the same `CATEGORY_ALIASES` object. They are compatibility
  names, not independent mappings, but should be explicitly documented as
  deprecated/provider-facing names.
- `audit/candidate_pools.py` contains the non-canonical category key `time` even
  though the public normalizer resolves `time` to `date`.
- `health_cond` is a real dataset-facing canonical category used by travel risk,
  transforms, indirect inference, and dependency code. `health_constraint`,
  required by the public vocabulary specification, is not yet represented.
- The canonical token formatter does not currently convert `.` to `_`.
- The public summary omits normalizer version, canonical count, normalized-token
  counts, and bounded unknown examples.
- Legal, finance, consumer, and travel categories are defined primarily by
  parser/dependency/baseline modules but are consumed by allocation, privacy,
  and audit code. They must remain canonical even when sparsely used.
- Transform strategy names such as `generic_obfuscate`, `age_bucket`, and
  `diagnosis_system_mapping` are not semantic categories and must not enter the
  canonical category set.

## Canonical coverage audit

All inspected Policy sets, Transform lookup tables, Direct Visibility category
sets, indirect graph endpoints, and joint template slots are canonical. The
only inspected non-canonical keyed category was the Audit-TIE decoy key `time`.
No Chinese aliases are present in the global alias table; Chinese mapping
remains explicitly out of scope for category normalization v1.
