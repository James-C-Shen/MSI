# Overlap resolution v1

Overlapping spans are connected into deterministic components (`O1`, `O2`, ...). Pair types are `exact_duplicate`, `same_span_category_conflict`, `nested`, `crossing`, and `disjoint`.

- Exact duplicate: equivalent replacements merge and retain provenance through `merged_into_unit_id`.
- Same-span category conflict: the request representative uses deterministic privacy, structural-category, action, compactness, source-offset, and unit-ID priority. The losing mention is explicitly suppressed.
- Nested: local/non-visible precise mentions take priority over visible structural or broad mentions. The manifest records the representative and reason.
- Crossing: the builder selects a deterministic representative by default. If resolution is disabled, status is `omitted_unresolved_crossing_overlap`; strict mode rejects the request.
- Disjoint: replacements are applied left-to-right and request offsets are derived from the final composed body.

The representative is not selected solely by longest or shortest span. Current priority is: non-visible privacy boundary, non-structural category, non-RETAIN changed action, compactness, source position, stable unit ID. Parser confidence can be added when providers expose calibrated scores; scores are never invented.

A visible parent that contains a LOCAL child is separately classified as `visible_parent_contains_local_child` and is a hard boundary error.
