# Search neighbor-mode comparison

`ordered_forward` is TE-MSI's default heuristic neighbor mode. For each
Information Unit it generates only the next candidate in
`ACTION_EXPANSION_ORDER`. The order preserves historical search behavior; it
does not define a privacy or Exposure ordering.

`all_actions` generates every other valid action for one Information Unit at a
time. It explores a more complete action graph and can recover states that a
one-way expansion cannot reach, at the cost of more generated states, Fast-TIE
evaluations, queue entries, and potentially cloud utility calls. `visited`, the
prepared-state cache, utility cache, `max_evaluations`, and optional
`max_generated_states` bound duplicate work.

Both modes prioritize discovered states using actual Fast-TIE Exposure. Neither
assumes that ABSTRACT and OBFUSCATE are monotonic. A multi-IU lazy priority
queue still has no global optimality guarantee because a low-Exposure state may
remain undiscovered behind another state; exhaustive checks are appropriate for
small test spaces.

The default remains `ordered_forward`. Compare existing offline results without
calling an API:

```bash
python scripts/compare_search_neighbor_modes.py \
  --ordered-forward ordered/search_results.jsonl \
  --all-actions all/search_results.jsonl \
  --out comparison.json \
  --report comparison.md
```

Use `all_actions` for bounded experiments, oracle comparisons, and cases where
the forward heuristic misses feasible policies. Use `ordered_forward` when
historical comparability and lower evaluation cost are primary.
