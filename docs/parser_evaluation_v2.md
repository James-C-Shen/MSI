# Parser evaluation v2

Parser evaluation separates span detection from category correctness. Matching is one-to-one using stable greedy maximum score; a prediction cannot match multiple gold units.

Span reports include exact, any-overlap, and configurable IoU precision/recall/F1. Category reports include accuracy conditional on exact span and IoU matches, plus macro and micro precision/recall/F1. Joint reports require both span and canonical category correctness. Per-category rows include gold and prediction counts, exact/IoU span matches, category true positives, and P/R/F1. An IoU-matched confusion matrix is emitted.

Privacy-weighted recall uses, in order: the gold IU's explicit privacy risk, then the existing project category privacy-risk estimator. It does not invent new risk weights. Identity recall covers canonical identity categories; medical-sensitive recall covers symptoms, diagnoses, history, medications, laboratory results, vital signs, and allergies; task-critical recall covers task-goal roles or dependency at least 0.5.

Subset metrics include `support`, `matched`, and `recall`; recall is `null`, not zero, when support is zero. Category `macro` is explicitly the union of gold and predicted labels, while `macro_gold_supported` reports only categories present in gold. Category micro and privacy-weighted recall require both an IoU span match and an exact canonical category match, so they are joint detection/classification diagnostics rather than pure conditional category accuracy.

Every generated audit records its evaluation provenance. The current MedQA v1 artifact uses `baseline_entity` normalized IU as non-human gold and, for the historical JSONL that omitted `parser_information_units`, boundary-resolved allocated IU as prediction fallback. Those metrics are not raw GLiNER model quality and are not ontology-aligned human-gold results.

An optional evaluation-only category map can produce a second coarse-ontology view without changing canonical categories or parser output. `configs/parser_ontology_medqa_coarse_v1.json` folds fine clinical labels into `medical_history`; fine and coarse reports must be presented together, and neither substitutes for ontology-aligned human annotation.

Calibration and held-out metrics must be reported separately. The stable MedQA split uses SHA-256 over `seed + "\0" + sample_id`, with a default 60/40 cutoff. Per-label GLiNER thresholds override the global threshold only when an explicit config is supplied. Threshold sweep operates on cached scored predictions and does not rerun GLiNER per threshold.

Threshold calibration never invents a threshold for a label with zero calibration gold support. Such labels are listed under `unsupported_labels`. An optional minimum precision floor can be applied before maximizing F1; labels for which no threshold meets the floor are also left unconfigured. This makes the global threshold the explicit fallback.
