"""Append-only local attack score cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class AttackCache:
    def __init__(self, path: str | Path, readonly: bool = False) -> None:
        self.path = Path(path)
        self.readonly = readonly
        self.values: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self._load()
        self.initial_entries = len(self.values)

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and isinstance(value.get("cache_key"), str):
                self.values[value["cache_key"]] = value

    def get(self, key: str) -> dict[str, Any] | None:
        value = self.values.get(key)
        if value is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(json.dumps(value, ensure_ascii=False))

    def put(self, key: str, value: dict[str, Any]) -> None:
        if self.readonly:
            return
        payload = {"cache_key": key, **value}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        self.values[key] = payload
        self.writes += 1

    def diagnostics(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "readonly": self.readonly,
            "entries": len(self.values),
            "initial_entries": self.initial_entries,
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
        }
