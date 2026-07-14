# Direct Visibility v2

Direct Visibility v2 is Fast-TIE's rule-based estimate of how much of one
information unit is directly observable by the cloud model. Its stable version
identifier is `direct_visibility_v2`.

The final cloud request is the highest-priority observation boundary. If a
complete raw value appears in that request, direct visibility is 1 regardless
of the selected action or visibility flag. Consequently, `LOCAL` is not an
absolute guarantee of zero leakage: it scores 0 only when the final request
does not contain the raw value or another directly transmitted representation.

`RETAIN` and any transformed text that preserves or contains the complete raw
value score 1. Structured partial coverage is bounded to `[0, 1]` and provides
a floor for the score. Category and transformation-strategy priors are
fallbacks used only after higher-authority boundary and exact-value checks.

The v2 acceptance suite established the following invariants: complete request
leakage scores 1, non-leaking local values score 0, retain values score 1,
request boundaries are checked on formal Fast-TIE estimates, partial coverage
is valid, string booleans are parsed safely, and unknown actions use a
conservative fallback. Candidate feature precomputation may omit request-boundary
checking because no final request exists at that stage.

The original v2 acceptance run passed 50 tests. Its fixed-policy checks reported
full request-boundary coverage, all-retain direct visibility of 1, local values
at 0 without leakage and 1 with leakage, zero request mismatches, zero visibility
conflicts, and zero unknown-action fallbacks. The partial-coverage and injected
local-leakage checks also passed.

Search expansion policy must not alter these scores. In particular, changing
neighbor generation or action expansion order is not a valid way to change the
Direct Visibility estimator or its priors.
