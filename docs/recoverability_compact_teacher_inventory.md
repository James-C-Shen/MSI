# Compact Recoverability Teacher inventory

Audited at Git commit `afcb2fcd8bd185cb74206c1be2c0f7ad30394659` on branch
`codex/fast-tie-direct-visibility-20260713`. The worktree contains the
uncommitted Recoverability GBT smoke implementation; data, model, cache, and
output directories are intentionally untracked.

| File/module | Current payload | Duplication | Size risk | Planned change |
|---|---|---|---|---|
| `scripts/run_recoverability_three_channel_audit.py` | One uncompressed, deeply nested Audit-TIE JSON row per sample/policy | Repeats task-independent Audit-TIE and unit metadata for every policy row | High | Write bounded target shards and retain the legacy writer only for compatibility |
| `te_msi/audit/recovery_attack.py` | Probabilities, ranks, hashes, guards, target/transformed strings and three-channel candidate scores | Full-observation scores occur in `candidate_scores`, all scores in `candidate_scores_by_channel`, and all scores again in `metadata.variant_candidate_scores` | High | Convert once to numeric channel arrays and hash-only metadata |
| `te_msi/audit/schemas.py` | Each `CandidateScore` stores candidate strings, aggregate scores, probabilities, rank and target flag | Candidate strings and derived probabilities are repeated per channel and target | High | Deduplicate candidate text into a private dictionary and persist only integer IDs in shards |
| `te_msi/audit/logprob_scorer.py` | Aggregate total/mean log probability and token count | No token-level sequence is returned | Low | Keep token-level debug disabled; store mean score and token count by default |
| `scripts/calibrate_recovery_probabilities.py` | Reads nested JSON candidate score dictionaries into memory | Requires verbose attack rows | Medium/high | Add a compact shard iterator yielding score vectors and metadata incrementally |
| `scripts/build_recoverability_gbt_dataset.py` | Joins calibrated nested Teacher JSON with the 908 MB policy file and emits uncompressed safe JSONL | Calibrated Teacher still contains full nested Audit-TIE rows | Medium | Stream compact labels and source rows; emit bounded safe feature shards |

## Concrete findings

1. The 18.6 GiB estimate came from the measured 106,324,084-byte c4 file for
   987 targets, multiplied by 30,835 targets and a conservative sixfold c16
   score-vector factor. It therefore includes complete Audit-TIE scaffolding,
   per-unit metadata and conservative score expansion; it is not the size of
   the 1,480,080 numeric scores alone.
2. Candidate records do **not** contain full prompts. Prompts are rebuilt for
   scoring and the result stores `prompt_hashes` plus guard diagnostics.
3. Candidate records do **not** repeat the complete cloud request. The attack
   metadata stores `request_hash`; the enclosing source policy file contains
   the request, but current raw Teacher result rows do not copy that source row.
4. No per-token log-probability sequence is currently serialized. Each
   candidate stores aggregate `total_logprob`, `mean_logprob`, and
   `token_count`.
5. Full and normalized candidate strings are serialized in every candidate
   score object and repeated across channels and targets.
6. Audit-TIE unit metadata is repeated for each policy result. Candidate score
   dictionaries are additionally triplicated through the fields described in
   the table.
7. The current Teacher result is uncompressed JSONL.
8. Temperature calibration needs channel mean-score vectors, correct index,
   valid candidate count, dataset/category/profile metadata, and deterministic
   flags. It does not need candidate text, prompt text, request text, ranks,
   derived probabilities, or token-level traces.
9. Student feature generation needs a row ID, calibrated labels, partition and
   grouping metadata plus the original runtime policy object while extracting
   features. It does not need prompts, candidate strings, or Teacher score
   vectors after labels are produced.
10. Prompt, request, candidate-set, entity, and run configuration identities can
    be represented by stable hashes in safe metadata.
11. Full prompts, requests, locators, guard details and candidate lists are only
    needed for a deterministic, strictly bounded private audit sample.
12. Current resume granularity is one sample-policy JSON row. Existing rows are
    loaded and keyed in memory.
13. A failed row is appended to `failures.jsonl`; there is no atomic shard
    commit, checksum validation, or compatible-run check before reuse.
14. The current runner filters by partition but produces a single result file;
    it has no dataset directory or bounded target shard.
15. The GBT smoke implementation and model/config builders are present as
    uncommitted source, tests, scripts and small configs. Raw outputs, training
    rows and Joblib artifacts remain untracked and must not be committed.

## Compact boundary

Safe output will contain versioned numeric arrays, hashes, bounded warnings,
counts and aggregate reports. Candidate text and any sampled prompt/request
payload will live below a local `private/` directory. A `.done.json` marker is
written only after atomic file replacement, fsync, checksum, row-alignment and
strict validation succeed.
