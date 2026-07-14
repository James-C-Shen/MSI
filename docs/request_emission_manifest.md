# Request emission manifest v1

The source-reconstructed request builder remains backward compatible: by default it returns a string. With `return_manifest=True` it returns `RequestBuildResult`, containing `request_text`, one manifest record per mention, warnings, and an overlap summary. The result can also be unpacked as `(request_text, emission_manifest)`.

Each record contains stable `unit_id`, `mention_id`, and `entity_group_id`; source and final request spans; action and visibility; emitted text; occurrence counts; overlap component; and merge/suppression references. The manifest is local audit data and is never included in the cloud request.

Supported statuses are:

- `emitted`
- `local_hidden`
- `merged_with_equivalent_unit`
- `emitted_via_equivalent_mention`
- `emitted_via_visible_parent`
- `suppressed_by_parent`
- `suppressed_by_overlap_resolution`
- `omitted_empty_transform`
- `omitted_invalid_span`
- `omitted_unresolved_crossing_overlap`
- `omitted_request_builder_error`

`request_span` is measured against the final request, after wrapper text and all replacements. Indirectly emitted records may reuse the representative mention's request span. Raw text in a manifest is sensitive local audit content; aggregate reports use hashes and do not print it by default.

`validate_request_emission_consistency` treats unexplained RETAIN omission, unexplained visible transform omission, builder errors, and unresolved crossing overlap as hard failures.
Suppression and merge statuses must reference an existing representative manifest record; stale embedded consistency reports are recomputed by strict boundary acceptance.
