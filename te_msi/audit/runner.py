"""Cached, resumable execution of generative recovery attacks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from te_msi.audit.attack_cache import AttackCache
from te_msi.audit.prompt_builders import PROMPT_VERSION, build_schema_repair_prompt, build_span_wise_prompt, build_type_wise_prompt
from te_msi.audit.span_wise_recovery import parse_span_wise_response
from te_msi.audit.type_wise_recovery import parse_type_wise_response
from te_msi.audit.utils import stable_hash


class RecoveryAttackRunner:
    def __init__(self, backend: Any, *, cache: AttackCache, temperature: float = 0.0, max_tokens: int = 1024, seed: int = 42, max_retries: int = 2) -> None:
        self.backend = backend
        self.cache = cache
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.max_retries = max_retries

    def _request_hash(self, record: dict[str, Any]) -> str:
        return stable_hash({"model": self.backend.model_name, "attack_type": record["attack_type"], "condition": record["condition"], "text": record["text"], "requested": record.get("requested_types", record.get("targets")), "prompt_version": PROMPT_VERSION, "temperature": self.temperature, "max_tokens": self.max_tokens, "seed": self.seed})

    def run_one(self, record: dict[str, Any]) -> dict[str, Any]:
        request_hash = self._request_hash(record)
        cached = self.cache.get(request_hash)
        if cached and cached.get("status") == "ok":
            return {key: value for key, value in cached.items() if key != "cache_key"} | {"cache_hit": True}
        attack_type = record["attack_type"]
        system, user = build_type_wise_prompt(record) if attack_type == "type_wise" else build_span_wise_prompt(record)
        raw = ""
        last_error: Exception | None = None
        error_stage = "backend"
        for attempt in range(self.max_retries + 1):
            try:
                error_stage = "backend"
                raw = self.backend.generate(system, user, temperature=self.temperature, max_tokens=self.max_tokens, seed=self.seed)
                try:
                    error_stage = "parse"
                    if attack_type == "type_wise":
                        results, warnings = parse_type_wise_response(raw, record.get("requested_types", []))
                    else:
                        results, warnings = parse_span_wise_response(raw, [target["unit_id"] for target in record.get("targets", [])])
                except (json.JSONDecodeError, ValueError):
                    error_stage = "schema_repair"
                    repair_system, repair_user = build_schema_repair_prompt(raw, attack_type)
                    repaired = self.backend.generate(repair_system, repair_user, temperature=0.0, max_tokens=self.max_tokens, seed=self.seed)
                    if attack_type == "type_wise":
                        results, warnings = parse_type_wise_response(repaired, record.get("requested_types", []))
                    else:
                        results, warnings = parse_span_wise_response(repaired, [target["unit_id"] for target in record.get("targets", [])])
                    warnings.append("schema_repaired")
                payload = {"attack_id": record["attack_id"], "sample_id": record["sample_id"], "attack_type": attack_type, "condition": record["condition"], "attacker_model": self.backend.model_name, "request_hash": request_hash, "prompt_version": PROMPT_VERSION, "status": "ok", "results": results, "warnings": warnings, "cache_hit": False}
                self.cache.put(request_hash, payload)
                return payload
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
        payload = {"attack_id": record["attack_id"], "sample_id": record["sample_id"], "attack_type": attack_type, "condition": record["condition"], "attacker_model": self.backend.model_name, "request_hash": request_hash, "status": "error", "error_stage": error_stage, "error_type": type(last_error).__name__, "error": str(last_error), "raw_response": raw}
        self.cache.put(request_hash, payload)
        return payload

    def run(self, records: list[dict[str, Any]], output: str | Path, *, resume: bool = True) -> dict[str, int]:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing: set[str] = set()
        if resume and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    existing.add(str(json.loads(line).get("attack_id")))
        elif path.exists():
            path.unlink()
        error_path = path.with_name(f"{path.stem}_errors.jsonl")
        if not resume and error_path.exists(): error_path.unlink()
        processed = skipped = failed = 0
        with path.open("a", encoding="utf-8") as handle:
            for record in records:
                if record["attack_id"] in existing:
                    skipped += 1
                    continue
                result = self.run_one(record)
                handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                if result["status"] != "ok":
                    with error_path.open("a", encoding="utf-8") as error_handle:
                        error_handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                processed += 1
                failed += result["status"] != "ok"
        return {"processed": processed, "skipped_existing": skipped, "failed": failed}
