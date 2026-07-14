"""Read-only shared request-boundary evidence for exposure components."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RequestBoundaryEvidence:
    raw_in_request: bool
    full_raw_match: bool
    partial_coverage: float
    request_boundary_checked: bool
    match_spans: tuple[tuple[int, int], ...] = ()
    match_reason: str | None = None
    generic_collision: bool = False
    explaining_mentions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["match_spans"] = [list(span) for span in self.match_spans]
        value["explaining_mentions"] = list(self.explaining_mentions)
        return value


def evidence_from_direct_visibility(
    metadata: dict[str, Any] | None,
    *,
    explaining_mentions: list[str] | None = None,
) -> RequestBoundaryEvidence | None:
    """Translate authoritative Direct Visibility metadata without rescoring it."""
    if not isinstance(metadata, dict):
        return None
    raw_in_request = bool(metadata.get("raw_value_found_in_cloud_request") is True)
    reason = str(metadata.get("reason") or "") or None
    return RequestBoundaryEvidence(
        raw_in_request=raw_in_request,
        full_raw_match=raw_in_request,
        partial_coverage=float(metadata.get("partial_coverage") or 0.0),
        request_boundary_checked=bool(metadata.get("request_boundary_checked") is True),
        match_reason=reason,
        generic_collision="generic" in str(reason or "").lower() and not raw_in_request,
        explaining_mentions=tuple(explaining_mentions or ()),
    )
