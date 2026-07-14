# All-retain utility feasibility anchor

The optional all-retain anchor distinguishes a search that did not find a
feasible policy from a utility constraint that even the maximum-information
all-retain policy cannot satisfy. The latter is reported as
`infeasible_under_all_retain`, not as a search-algorithm failure.

The anchor is disabled by default, preserving historical search order and API
counts. Enable it with `--evaluate-all-retain-anchor`. It runs after the normal
search for diagnostics only: it does not replace the selected policy, stop the
queue early, lower the utility threshold, or change action priorities.

The implementation reuses the same AllocationPolicy builder, cloud observation
and request path, Exposure estimator, Utility estimator, prepared-state cache,
utility cache, response cache, and API client. If all-retain was already
evaluated, no duplicate utility or cloud call occurs.

Metadata records anchor status, all-retain Exposure and Utility, threshold,
feasibility, cache hits, and separate search, anchor, and total API-call counts.
An evaluator exception produces `all_retain_anchor_status=error` and unknown
feasibility; it is never silently converted into an infeasible result.
