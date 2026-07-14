# MedQA Boundary-Consistent IU Pipeline v1

This experiment links parser mentions, allocation, transformation, overlap resolution, final request emission, mention Direct Visibility, and entity Direct Visibility.

The formal run uses the local GLiNER model, generic `[private detail omitted]` placeholders, source-reconstructed requests, manifest consistency validation, and default mention-level Fast-TIE totals. Entity Direct Visibility is emitted as a parallel max aggregation.

Static acceptance requires zero unexplained RETAIN or visible-transform omissions, zero builder errors, zero unresolved crossing overlaps, and zero unknown, reconstruction, instruction, placeholder, or visible-parent LOCAL leaks. Duplicate-entity exposure is allowed only with a stable entity ID, an explaining visible mention, and entity Direct Visibility equal to one.

The real all-retain utility feasibility run is deliberately manual. After static acceptance, a fixed held-out subset can be run with:

```bash
python scripts/run_operationalize_dm_benchmark.py \
  --input outputs/medqa_direct_visibility_e2e/medqa_normalized.jsonl \
  --output-dir outputs/medqa_all_retain_utility_v1 \
  --sample-ids <20-to-30-heldout-ids> \
  --evaluate-all-retain-anchor --run-cloud \
  --cloud-model <model> --utility-threshold 0.8
```

No automated test invokes a real API. Recoverability v2, semantic synonym entity linking, and default entity-level Fast-TIE totals are outside this version.

Parser reports distinguish fine canonical evaluation from an optional coarse, evaluation-only ontology map. Current MedQA parser metrics use normalized `baseline_entity` IU as non-human gold and boundary-resolved allocated IU fallback as predictions; zero-support subset recall is reported as `null`. These diagnostics must not be presented as raw GLiNER or ontology-aligned human-gold performance.
