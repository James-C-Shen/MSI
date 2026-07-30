"""Shared frozen-data and reference-response protocol for paired experiments.

The P0 methods must consume the same normalized rows and, for open-ended
datasets, the same All-Disclose answer.  This module deliberately contains no
model-specific logic; it only validates and persists the pairing artifacts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


DATASETS = {"medqa", "casehold", "wildchat", "sharegpt"}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{source}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def load_frozen_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load frozen rows and reject accidental sample duplication/conflicts."""
    rows = read_jsonl(path)
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "").strip()
        dataset = str(row.get("dataset") or "").lower().strip()
        if not sample_id:
            raise ValueError("Frozen row is missing sample_id")
        if dataset not in DATASETS:
            raise ValueError(f"Unsupported frozen dataset {dataset!r} for {sample_id}")
        if not isinstance(row.get("p0_frozen"), dict):
            raise ValueError(f"Frozen row {sample_id} is missing p0_frozen provenance")
        if not str(row.get("prompt") or "").strip():
            raise ValueError(f"Frozen row {sample_id} is missing prompt")
        baseline = row.get("baseline")
        if not isinstance(baseline, dict):
            raise ValueError(f"Frozen row {sample_id} is missing baseline maps")
        for field in ("pii_dict", "variants_map", "redact_map", "abstract_map"):
            if not isinstance(baseline.get(field), dict):
                raise ValueError(f"Frozen row {sample_id} baseline.{field} must be an object")
        previous = by_id.get(sample_id)
        if previous is not None and sha256_json(previous) != sha256_json(row):
            raise ValueError(f"Conflicting frozen rows share sample_id={sample_id!r}")
        by_id[sample_id] = row
    return [by_id[key] for key in sorted(by_id)]


def frozen_manifest(rows: list[dict[str, Any]], input_path: str | Path) -> dict[str, Any]:
    return {
        "schema": "operationalize_dm_paired_frozen_v1",
        "input": str(Path(input_path)),
        "rows": len(rows),
        "datasets": {
            dataset: sum(str(row.get("dataset", "")).lower() == dataset for row in rows)
            for dataset in sorted(DATASETS)
            if any(str(row.get("dataset", "")).lower() == dataset for row in rows)
        },
        "frozen_samples_sha256": sha256_json(rows),
    }


class ReferenceResponseStore:
    """Sample-ID keyed JSONL store for shared All-Disclose answers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            for row in read_jsonl(self.path):
                sample_id = str(row.get("sample_id") or "").strip()
                response = row.get("response", row.get("reference_response"))
                if sample_id and isinstance(response, str):
                    self._records[sample_id] = dict(row)

    def get(self, sample_id: str) -> dict[str, Any] | None:
        return self._records.get(str(sample_id))

    def put(
        self,
        *,
        sample_id: str,
        dataset: str,
        prompt: str,
        response: str,
        model: str,
        base_url: str | None,
        thinking_mode: str,
    ) -> dict[str, Any]:
        record = {
            "sample_id": str(sample_id),
            "dataset": str(dataset).lower(),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "response": str(response),
            "model": str(model),
            "base_url": base_url,
            "thinking_mode": str(thinking_mode),
        }
        previous = self._records.get(str(sample_id))
        if previous is not None and str(previous.get("response", "")) != str(response):
            raise ValueError(f"Reference response conflict for sample_id={sample_id!r}")
        self._records[str(sample_id)] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            for key in sorted(self._records):
                handle.write(canonical_json(self._records[key]) + "\n")
        return record


def frozen_row_to_original_record(row: dict[str, Any], line_number: int = 1) -> dict[str, Any]:
    """Adapt one frozen normalized row to the upstream baseline schema."""
    baseline = row["baseline"]
    sample_id = str(row["sample_id"])
    return {
        "index": line_number,
        "conversation_hash": sample_id,
        "user_message": str(row["prompt"]),
        "original_message": str(row["prompt"]),
        "pii_dict": dict(baseline["pii_dict"]),
        "variants_map": dict(baseline["variants_map"]),
        "redact_map": dict(baseline["redact_map"]),
        "abstract_map": dict(baseline["abstract_map"]),
    }
