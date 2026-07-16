# Action-conditioned minimum-exposure MSI v1

For Information Units `I = {u1, ..., uN}`, an `AllocationPolicy` is a policy
`π: I → {Local, Abstract, Obfuscate, Retain}`. Its logical support is
`Sπ = {ui | π(ui) != Local}`. This support records participation in cloud
inference; it is not the cloud-visible representation.

Request emission applies transforms, overlap resolution, equivalent-mention
merging, and serialization to produce `Zπ`. `CloudRequestArtifact` represents
the final request boundary, while `CloudObservation Oπ = (Zπ, Mπ)` also records
request and emission metadata.

For an end-task utility threshold `τ`, the feasible set is
`Πτ = {π | U(T, π) >= τ}`. MSI policies minimize `TIE(Oπ)` over `Πτ`.
Consequently, an MSI representation is `Zπ*`, not merely `Sπ*`. Support size is
never the primary objective; it is only a deterministic tie-break after equal
TIE (and communication cost). A larger support can therefore be preferable
when it yields lower exposure.

Search outcomes have four explicit states:

- `exact`: the complete finite candidate action space was enumerated with true
  end-task utility, and the minimum-TIE feasible policy was selected.
- `approximate`: a heuristic or truncated search selected the minimum-TIE
  policy among the formally evaluated feasible policies.
- `infeasible`: end-task utility was evaluated but no evaluated policy met the
  threshold. A best-effort fallback may still be executed, but it is not MSI.
- `unevaluated`: end-task utility evidence is unavailable. Dry-run,
  placeholders, and dependency-coverage surrogates are in this state and
  cannot produce `MSIRepresentation`.

The exact claim is limited to the enumerated candidate action space. With four
actions and `N` IUs, that space is `4^N`; there is no fifth “MSI membership”
action. Dependency estimates may prioritize search, but do not determine MSI
membership or task sufficiency.
