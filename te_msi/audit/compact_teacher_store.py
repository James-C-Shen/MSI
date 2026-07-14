"""Compact, atomic, checksummed storage for Recoverability Teacher scores.

The public shard payload is hash/structure/numeric only. Candidate strings and
bounded prompt samples belong under the caller's private output directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable, Iterator

import numpy as np

from te_msi.audit.utils import stable_hash


RECOVERY_TEACHER_COMPACT_FORMAT_VERSION = "recoverability_teacher_compact_v1"
TEACHER_DONE_NAME_PATTERN = re.compile(r"shard_\d{6}\.done\.json")
CHANNELS = ("prior", "target_channel", "full_observation")
CHANNEL_INDEX = {name: index for index, name in enumerate(CHANNELS)}
DEFAULT_MAX_CANDIDATES = 16
INVALID_CANDIDATE_ID = -1
FORBIDDEN_METADATA_FIELDS = {
    "prompt", "prompt_text", "request", "request_text", "minimal_cloud_request",
    "raw_content", "target_value", "transformed_content", "candidate", "candidates",
    "candidate_text", "token_logprobs", "token_level_logprobs", "emission_manifest",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_row_id(sample_id: str, policy_name: str, unit_id: str) -> str:
    return stable_hash({"sample_id": sample_id, "policy_name": policy_name, "unit_id": unit_id})[:32]


def _candidate_id(candidate_hash: str) -> int:
    value = int(candidate_hash[:8], 16) & 0x7FFFFFFF
    return value or 1


def validate_safe_metadata(metadata: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    stack: list[tuple[str, Any]] = [("", metadata)]
    while stack:
        prefix, value = stack.pop()
        if isinstance(value, dict):
            for key, child in value.items():
                lowered = str(key).lower()
                path = f"{prefix}.{key}" if prefix else str(key)
                if lowered in FORBIDDEN_METADATA_FIELDS:
                    failures.append(path)
                stack.append((path, child))
        elif isinstance(value, (list, tuple)):
            stack.extend((f"{prefix}[{index}]", child) for index, child in enumerate(value))
    return sorted(set(failures))


@dataclass(frozen=True)
class CandidateDictionaryRecord:
    candidate_id: int
    canonical_category: str
    normalized_candidate: str
    candidate_hash: str
    pool_source: str
    pool_version: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class CandidateDictionary:
    """Private content-addressed candidate dictionary with collision checks."""

    def __init__(self) -> None:
        self._by_hash: dict[str, CandidateDictionaryRecord] = {}
        self._hash_by_id: dict[int, str] = {}

    def add(
        self, candidate: str, *, category: str, pool_source: str, pool_version: str,
    ) -> int:
        normalized = " ".join(str(candidate).strip().lower().split())
        candidate_hash = stable_hash(normalized)
        existing = self._by_hash.get(candidate_hash)
        if existing is not None:
            return existing.candidate_id
        candidate_id = _candidate_id(candidate_hash)
        collision = self._hash_by_id.get(candidate_id)
        if collision is not None and collision != candidate_hash:
            raise ValueError(f"Candidate dictionary int32 collision for id {candidate_id}")
        record = CandidateDictionaryRecord(
            candidate_id=candidate_id, canonical_category=str(category),
            normalized_candidate=normalized, candidate_hash=candidate_hash,
            pool_source=str(pool_source), pool_version=str(pool_version),
        )
        self._by_hash[candidate_hash] = record
        self._hash_by_id[candidate_id] = candidate_hash
        return candidate_id

    def records(self) -> list[dict[str, Any]]:
        return [record.to_dict() for record in sorted(self._by_hash.values(), key=lambda item: item.candidate_id)]

    def __len__(self) -> int:
        return len(self._by_hash)

    def write_private(self, path: Path) -> None:
        _atomic_gzip_jsonl(path, self.records())

    @classmethod
    def load_private(cls, path: Path) -> "CandidateDictionary":
        dictionary = cls()
        if not path.is_file():
            return dictionary
        for value in read_gzip_jsonl(path):
            record = CandidateDictionaryRecord(**value)
            existing = dictionary._hash_by_id.get(record.candidate_id)
            if existing is not None and existing != record.candidate_hash:
                raise ValueError(f"Candidate dictionary collision while loading {path}")
            dictionary._by_hash[record.candidate_hash] = record
            dictionary._hash_by_id[record.candidate_id] = record.candidate_hash
        return dictionary


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def _gzip_jsonl_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    destination = io.BytesIO()
    with gzip.GzipFile(fileobj=destination, mode="wb", mtime=0) as compressed:
        for row in rows:
            compressed.write((json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode())
    return destination.getvalue()


def _atomic_gzip_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    _atomic_bytes(path, _gzip_jsonl_bytes(rows))


def write_private_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Atomically write bounded private/debug JSONL with deterministic gzip."""
    _atomic_gzip_jsonl(path, rows)


def write_safe_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Atomically write validated safe/feature JSONL with gzip compression."""
    _atomic_gzip_jsonl(path, rows)


def write_json_atomic(path: Path, value: Any) -> None:
    _atomic_json(path, value)


def _npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    destination = io.BytesIO()
    np.savez_compressed(destination, **arrays)
    return destination.getvalue()


def _score_arrays(
    targets: list[dict[str, Any]], candidate_dictionary: CandidateDictionary,
    *, max_candidates: int, store_total_logprob: bool,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    count = len(targets)
    means = np.full((count, 3, max_candidates), np.nan, dtype=np.float32)
    totals = np.full((count, 3, max_candidates), np.nan, dtype=np.float32)
    token_counts = np.zeros((count, 3, max_candidates), dtype=np.int16)
    masks = np.zeros((count, 3, max_candidates), dtype=np.bool_)
    actual_counts = np.zeros(count, dtype=np.int16)
    correct_indices = np.full((count, 3), -1, dtype=np.int16)
    model_called = np.zeros((count, 3), dtype=np.bool_)
    deterministic = np.zeros(count, dtype=np.bool_)
    candidate_ids = np.full((count, max_candidates), INVALID_CANDIDATE_ID, dtype=np.int32)
    row_ids = np.asarray([str(target["metadata"]["row_id"]) for target in targets], dtype="U64")
    for row_index, target in enumerate(targets):
        metadata = target["metadata"]
        deterministic[row_index] = bool(metadata.get("deterministic_observation"))
        channel_scores = target.get("channel_scores") or {}
        canonical_candidates: list[dict[str, Any]] | None = None
        for channel_name, channel_index in CHANNEL_INDEX.items():
            scores = list(channel_scores.get(channel_name) or [])
            if channel_name == "full_observation" and deterministic[row_index]:
                if scores:
                    raise ValueError("Deterministic observation must not contain fabricated scores")
                continue
            if len(scores) > max_candidates:
                raise ValueError(f"Actual candidate count exceeds max_candidates={max_candidates}")
            if not scores:
                continue
            model_called[row_index, channel_index] = True
            hashes = [stable_hash(" ".join(str(score["candidate"]).strip().lower().split())) for score in scores]
            if canonical_candidates is None:
                canonical_candidates = scores
                actual_counts[row_index] = len(scores)
                for index, score in enumerate(scores):
                    candidate_ids[row_index, index] = candidate_dictionary.add(
                        score["candidate"], category=metadata.get("canonical_category", "unknown"),
                        pool_source=metadata.get("candidate_pool_source", "unknown"),
                        pool_version=metadata.get("candidate_pool_version", "unknown"),
                    )
            else:
                reference = [stable_hash(" ".join(str(score["candidate"]).strip().lower().split())) for score in canonical_candidates]
                if hashes != reference:
                    raise ValueError("Candidate identity/order mismatch across Teacher channels")
            targets_in_channel = [index for index, score in enumerate(scores) if bool(score.get("is_target"))]
            if len(targets_in_channel) != 1:
                raise ValueError(f"Expected one correct candidate in {channel_name}, got {len(targets_in_channel)}")
            correct_indices[row_index, channel_index] = targets_in_channel[0]
            for candidate_index, score in enumerate(scores):
                mean = float(score["mean_logprob"])
                total = float(score.get("total_logprob", mean))
                if not math.isfinite(mean) or not math.isfinite(total):
                    raise ValueError("Valid candidate score is NaN or infinite")
                means[row_index, channel_index, candidate_index] = mean
                totals[row_index, channel_index, candidate_index] = total
                token_counts[row_index, channel_index, candidate_index] = int(score.get("token_count", 0))
                masks[row_index, channel_index, candidate_index] = True
        if deterministic[row_index] and actual_counts[row_index] == 0:
            raise ValueError("Deterministic observation still requires prior/target candidate scores")
    score_arrays = {
        "row_ids": row_ids,
        "score_mean_logprob": means,
        "token_counts": token_counts,
        "actual_candidate_counts": actual_counts,
        "correct_candidate_indices": correct_indices,
        "model_called_flags": model_called,
        "deterministic_observation_flags": deterministic,
        "valid_score_masks": masks,
        "channel_names": np.asarray(CHANNELS, dtype="U32"),
    }
    if store_total_logprob:
        score_arrays["score_total_logprob"] = totals
    candidate_arrays = {"row_ids": row_ids, "candidate_id_matrix": candidate_ids}
    return score_arrays, candidate_arrays


def validate_score_arrays(arrays: dict[str, np.ndarray], *, max_candidates: int) -> list[str]:
    failures: list[str] = []
    row_count = len(arrays.get("row_ids", []))
    expected = (row_count, 3, max_candidates)
    for name in ("score_mean_logprob", "token_counts", "valid_score_masks"):
        if name not in arrays or arrays[name].shape != expected:
            failures.append(f"invalid_shape:{name}")
    means = arrays.get("score_mean_logprob")
    masks = arrays.get("valid_score_masks")
    if means is not None and masks is not None:
        if np.any(~np.isfinite(means[masks])):
            failures.append("non_finite_valid_score")
        if np.any(np.isfinite(means[~masks])):
            failures.append("invalid_padding_is_not_nan")
    if arrays.get("score_mean_logprob", np.asarray([])).dtype != np.float32:
        failures.append("mean_score_dtype_not_float32")
    if arrays.get("token_counts", np.asarray([])).dtype != np.int16:
        failures.append("token_count_dtype_not_int16")
    deterministic = arrays.get("deterministic_observation_flags", np.zeros(row_count, dtype=bool))
    model_called = arrays.get("model_called_flags", np.zeros((row_count, 3), dtype=bool))
    if np.any(model_called[deterministic, CHANNEL_INDEX["full_observation"]]):
        failures.append("deterministic_observation_model_called")
    if masks is not None and np.any(masks[deterministic, CHANNEL_INDEX["full_observation"], :]):
        failures.append("deterministic_observation_has_scores")
    return failures


def write_teacher_shard(
    directory: Path,
    *,
    shard_id: int,
    partition: str,
    dataset: str,
    targets: list[dict[str, Any]],
    candidate_dictionary: CandidateDictionary,
    run_config_hash: str,
    git_commit: str,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    store_total_logprob: bool = False,
    failed_target_count: int = 0,
    candidate_dictionary_path: Path | None = None,
) -> dict[str, Any]:
    if not targets:
        raise ValueError("Cannot write an empty compact Teacher shard")
    metadata = [dict(target["metadata"]) for target in targets]
    forbidden = [field for row in metadata for field in validate_safe_metadata(row)]
    if forbidden:
        raise ValueError(f"Unsafe fields in compact Teacher metadata: {sorted(set(forbidden))}")
    row_ids = [str(row.get("row_id")) for row in metadata]
    if len(row_ids) != len(set(row_ids)) or any(not value for value in row_ids):
        raise ValueError("Compact Teacher row IDs must be unique and non-empty")
    score_arrays, candidate_arrays = _score_arrays(
        targets, candidate_dictionary, max_candidates=max_candidates,
        store_total_logprob=store_total_logprob,
    )
    failures = validate_score_arrays(score_arrays, max_candidates=max_candidates)
    if failures:
        raise ValueError(f"Compact Teacher score validation failed: {failures}")
    if list(score_arrays["row_ids"]) != row_ids or list(candidate_arrays["row_ids"]) != row_ids:
        raise ValueError("Compact Teacher row alignment failed")
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"shard_{shard_id:06d}"
    scores_path = directory / f"{prefix}.scores.npz"
    metadata_path = directory / f"{prefix}.metadata.jsonl.gz"
    candidates_path = directory / f"{prefix}.candidates.npz"
    done_path = directory / f"{prefix}.done.json"
    created_at = utc_now()
    _atomic_bytes(scores_path, _npz_bytes(score_arrays))
    _atomic_gzip_jsonl(metadata_path, metadata)
    _atomic_bytes(candidates_path, _npz_bytes(candidate_arrays))
    if candidate_dictionary_path is not None:
        # Commit the private dictionary before publishing the shard's done
        # marker so every resumable candidate ID is already resolvable.
        candidate_dictionary.write_private(candidate_dictionary_path)
    done = {
        "format_version": RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
        "shard_id": shard_id, "partition": partition, "dataset": dataset,
        "expected_target_count": len(targets), "completed_target_count": len(targets),
        "failed_target_count": int(failed_target_count),
        "scores_file": scores_path.name, "scores_sha256": sha256_file(scores_path),
        "scores_size_bytes": scores_path.stat().st_size,
        "metadata_file": metadata_path.name, "metadata_sha256": sha256_file(metadata_path),
        "metadata_size_bytes": metadata_path.stat().st_size,
        "candidate_file": candidates_path.name, "candidate_sha256": sha256_file(candidates_path),
        "candidate_size_bytes": candidates_path.stat().st_size,
        "prompt_guard_pass": all(bool(row.get("prompt_guard_pass")) for row in metadata),
        "candidate_hash_match_pass": all(bool(row.get("candidate_hash_match_pass")) for row in metadata),
        "no_nan_inf_pass": True,
        "duplicate_row_ids": 0, "run_config_hash": run_config_hash,
        "git_commit": git_commit, "created_at": created_at, "completed_at": utc_now(),
        "store_total_logprob": bool(store_total_logprob), "token_level_debug_stored": False,
    }
    if not done["prompt_guard_pass"] or not done["candidate_hash_match_pass"]:
        raise ValueError("Strict prompt/candidate identity checks failed; done marker not written")
    _atomic_json(done_path, done)
    return done


def _score_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return dict(value)


def compact_target_from_audit(
    source_row: dict[str, Any],
    audit_unit: dict[str, Any],
    *,
    dataset: str,
    partition: str,
    candidate_pool_version: str,
) -> dict[str, Any]:
    """Convert one verbose Audit-TIE target to the compact writer contract."""
    attack = audit_unit.get("recovery_attack") or {}
    if hasattr(attack, "to_dict"):
        attack = attack.to_dict()
    if not attack:
        raise ValueError("Audit unit has no recovery attack")
    unit_id = str(audit_unit.get("unit_id") or attack.get("unit_id") or "")
    allocation_units = (source_row.get("allocation_policy") or {}).get("allocated_units") or []
    allocated = next((unit for unit in allocation_units if str(unit.get("unit_id") or unit.get("id")) == unit_id), {})
    manifest = source_row.get("request_emission_manifest") or []
    emission = next((
        record for record in manifest
        if str(record.get("mention_id") or record.get("unit_id") or "") == unit_id
    ), {})
    metadata_detail = attack.get("metadata") or {}
    prompt_hashes = attack.get("prompt_hashes") or {}
    prompt_guards = metadata_detail.get("prompt_guards") or {}
    channel_scores = {
        channel: [_score_dict(score) for score in scores]
        for channel, scores in (attack.get("candidate_scores_by_channel") or {}).items()
        if channel in CHANNEL_INDEX
    }
    deterministic = bool(attack.get("deterministic_observation"))
    channel_scores.setdefault("prior", [])
    channel_scores.setdefault("target_channel", [])
    channel_scores.setdefault("full_observation", [])
    first_scores = channel_scores["prior"] or channel_scores["target_channel"]
    correct_indices = [index for index, score in enumerate(first_scores) if bool(score.get("is_target"))]
    direct_boundary = metadata_detail.get("direct_boundary") or {}
    raw_visible = bool(
        direct_boundary.get("raw_value_found_in_cloud_request")
        or deterministic
    )
    transformed = str(attack.get("transformed_value") or "")
    raw = str(attack.get("target_value") or "")
    exact_emitted = bool(raw and transformed and raw.strip() == transformed.strip())
    entity_value = str(
        allocated.get("entity_group_id") or audit_unit.get("entity_group_id") or unit_id
    )
    all_hashes = metadata_detail.get("candidate_set_hashes") or {}
    candidate_hash_match = bool(metadata_detail.get("candidate_set_hash_consistent"))
    guard_pass = bool(attack.get("leakage_guard_passed")) and all(
        bool(value.get("passed")) for value in prompt_guards.values()
    )
    sample_id = str(source_row.get("sample_id") or "")
    policy_name = str(source_row.get("policy_name") or "")
    return {
        "metadata": {
            "row_id": stable_row_id(sample_id, policy_name, unit_id),
            "dataset": str(dataset).lower(), "partition": partition,
            "sample_id": sample_id, "policy_name": policy_name, "unit_id": unit_id,
            "mention_id": str(allocated.get("mention_id") or unit_id),
            "entity_group_id_hash": stable_hash(entity_value),
            "canonical_category": str(attack.get("semantic_category") or audit_unit.get("semantic_category") or "unknown"),
            "action": str(attack.get("action") or audit_unit.get("action") or "unknown"),
            "strategy": str(attack.get("strategy") or audit_unit.get("strategy") or "unknown"),
            "emission_status": str(emission.get("emission_status") or "unknown"),
            "attacker_profile": str(attack.get("attacker_profile_id") or "unknown"),
            "locator_mode": str(attack.get("locator_mode") or "unknown"),
            "configured_candidate_count": int(attack.get("configured_max_candidates") or 0),
            "actual_candidate_count": int(attack.get("actual_candidate_count") or len(first_scores)),
            "correct_candidate_index": correct_indices[0] if len(correct_indices) == 1 else -1,
            "target_injected_for_evaluation": bool(attack.get("target_injected_for_evaluation")),
            "target_was_in_pool_before_injection": attack.get("target_was_in_pool_before_injection"),
            "deterministic_observation": deterministic,
            "current_target_exact_emitted": exact_emitted,
            "raw_visible_in_actual_request": raw_visible,
            "same_entity_visible_elsewhere": bool(metadata_detail.get("same_entity_visible_elsewhere")),
            "candidate_set_hash": str(attack.get("candidate_set_hash") or next(iter(all_hashes.values()), "")),
            "candidate_hash_match_pass": candidate_hash_match,
            "prompt_hash_prior": prompt_hashes.get("prior"),
            "prompt_hash_target": prompt_hashes.get("target_channel"),
            "prompt_hash_observation": prompt_hashes.get("full_observation"),
            "request_hash": metadata_detail.get("request_hash"),
            "prompt_guard_pass": guard_pass,
            "prompt_guard_results": {
                channel: {"passed": bool(value.get("passed")), "reason": value.get("reason")}
                for channel, value in prompt_guards.items()
            },
            "candidate_pool_source": str(attack.get("candidate_set_source") or "unknown"),
            "candidate_pool_version": str(candidate_pool_version),
            "prior_model_called": bool(attack.get("prior_model_called")),
            "target_model_called": bool(attack.get("target_model_called")),
            "observation_model_called": bool(attack.get("observation_model_called")),
            "warnings": list(attack.get("warnings") or []), "error_code": None,
        },
        "channel_scores": channel_scores,
    }


def validate_done_marker(done_path: Path, *, run_config_hash: str | None = None) -> dict[str, Any]:
    failures: list[str] = []
    try:
        done = json.loads(done_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"valid": False, "failures": [f"invalid_done_json:{type(exc).__name__}"], "done": {}}
    if done.get("format_version") != RECOVERY_TEACHER_COMPACT_FORMAT_VERSION:
        failures.append("format_version_mismatch")
    if run_config_hash is not None and done.get("run_config_hash") != run_config_hash:
        failures.append("run_config_hash_mismatch")
    if done.get("completed_target_count") != done.get("expected_target_count"):
        failures.append("target_count_mismatch")
    for prefix in ("scores", "metadata", "candidate"):
        path = done_path.parent / str(done.get(f"{prefix}_file", ""))
        if not path.is_file():
            failures.append(f"missing_{prefix}_file")
            continue
        if sha256_file(path) != done.get(f"{prefix}_sha256"):
            failures.append(f"{prefix}_checksum_mismatch")
        if path.stat().st_size != done.get(f"{prefix}_size_bytes"):
            failures.append(f"{prefix}_size_mismatch")
    for name in ("prompt_guard_pass", "candidate_hash_match_pass", "no_nan_inf_pass"):
        if done.get(name) is not True:
            failures.append(f"strict_check_failed:{name}")
    return {"valid": not failures, "failures": failures, "done": done}


def teacher_done_paths(root: Path, *, recursive: bool = False) -> list[Path]:
    """Return raw Teacher markers, excluding labels/features completion files."""
    candidates = root.rglob("*.done.json") if recursive else root.glob("*.done.json")
    return sorted(path for path in candidates if TEACHER_DONE_NAME_PATTERN.fullmatch(path.name))


def scan_teacher_shards(directory: Path, *, run_config_hash: str | None = None) -> dict[str, Any]:
    valid, invalid = [], []
    for done_path in teacher_done_paths(directory):
        result = validate_done_marker(done_path, run_config_hash=run_config_hash)
        item = {"done_path": str(done_path), "shard_id": result["done"].get("shard_id"), "failures": result["failures"]}
        (valid if result["valid"] else invalid).append(item)
    temporary = sorted(str(path) for path in directory.glob("*.tmp"))
    orphan_payloads = sorted(
        str(path) for pattern in ("shard_*.scores.npz", "shard_*.metadata.jsonl.gz", "shard_*.candidates.npz")
        for path in directory.glob(pattern)
        if not path.with_name(path.name.split(".")[0] + ".done.json").exists()
    )
    return {
        "format_version": RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
        "valid_shards": valid, "invalid_shards": invalid,
        "temporary_files": temporary, "orphan_payloads": orphan_payloads,
        "resume_skip_shard_ids": [item["shard_id"] for item in valid],
    }


def read_gzip_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def iter_teacher_shards(directory: Path, *, run_config_hash: str | None = None) -> Iterator[dict[str, Any]]:
    for done_path in teacher_done_paths(directory):
        validation = validate_done_marker(done_path, run_config_hash=run_config_hash)
        if not validation["valid"]:
            raise ValueError(f"Invalid compact Teacher shard {done_path}: {validation['failures']}")
        done = validation["done"]
        with np.load(directory / done["scores_file"], allow_pickle=False) as scores_handle:
            scores = {name: scores_handle[name] for name in scores_handle.files}
        with np.load(directory / done["candidate_file"], allow_pickle=False) as candidate_handle:
            candidates = {name: candidate_handle[name] for name in candidate_handle.files}
        metadata = list(read_gzip_jsonl(directory / done["metadata_file"]))
        row_ids = [str(value) for value in scores["row_ids"]]
        if row_ids != [str(value) for value in candidates["row_ids"]] or row_ids != [str(row["row_id"]) for row in metadata]:
            raise ValueError(f"Compact Teacher row alignment mismatch in {done_path}")
        yield {"done": done, "scores": scores, "candidates": candidates, "metadata": metadata}


def iter_temperature_records(directory: Path, *, run_config_hash: str | None = None) -> Iterator[dict[str, Any]]:
    """Yield compact calibration inputs without candidate text or invalid padding."""
    for shard in iter_teacher_shards(directory, run_config_hash=run_config_hash):
        arrays = shard["scores"]
        for row_index, metadata in enumerate(shard["metadata"]):
            deterministic = bool(arrays["deterministic_observation_flags"][row_index])
            for channel_index, channel in enumerate(CHANNELS):
                mask = arrays["valid_score_masks"][row_index, channel_index]
                if channel == "full_observation" and deterministic:
                    yield {
                        "row_id": metadata["row_id"], "dataset": metadata["dataset"],
                        "category": metadata["canonical_category"], "channel": channel,
                        "semantic_category": metadata["canonical_category"],
                        "action": metadata.get("action"), "strategy": metadata.get("strategy"),
                        "emission_status": metadata.get("emission_status"),
                        "candidate_count": 0,
                        "scores": [], "correct_index": -1, "actual_candidate_count": 0,
                        "deterministic": True,
                    }
                    continue
                scores = arrays["score_mean_logprob"][row_index, channel_index][mask].astype(float).tolist()
                correct_index = int(arrays["correct_candidate_indices"][row_index, channel_index])
                if not scores or not 0 <= correct_index < len(scores):
                    raise ValueError(f"Invalid calibration vector for row {metadata['row_id']} channel {channel}")
                yield {
                    "row_id": metadata["row_id"], "dataset": metadata["dataset"],
                    "category": metadata["canonical_category"], "channel": channel,
                    "semantic_category": metadata["canonical_category"],
                    "action": metadata.get("action"), "strategy": metadata.get("strategy"),
                    "emission_status": metadata.get("emission_status"),
                    "candidate_count": len(scores),
                    "scores": scores, "correct_index": correct_index,
                    "actual_candidate_count": len(scores), "deterministic": False,
                }


def write_calibrated_label_shard(
    teacher_directory: Path,
    *,
    shard_id: int,
    temperature_artifact: dict[str, Any],
) -> dict[str, Any]:
    """Apply frozen temperatures and atomically persist aligned float32 labels."""
    from te_msi.audit.recovery_calibration import apply_recovery_calibration

    done_path = teacher_directory / f"shard_{shard_id:06d}.done.json"
    validation = validate_done_marker(done_path)
    if not validation["valid"]:
        raise ValueError(f"Cannot label invalid compact shard: {validation['failures']}")
    done = validation["done"]
    shard = next(
        value for value in iter_teacher_shards(teacher_directory)
        if int(value["done"]["shard_id"]) == shard_id
    )
    arrays, metadata = shard["scores"], shard["metadata"]
    count = len(metadata)
    raw = np.full((count, 3), np.nan, dtype=np.float32)
    calibrated = np.full((count, 3), np.nan, dtype=np.float32)
    temperatures = np.full((count, 3), np.nan, dtype=np.float32)
    calibrated_flags = np.zeros((count, 3), dtype=np.bool_)
    keys = np.full((count, 3), "", dtype="U160")
    deterministic = arrays["deterministic_observation_flags"].astype(np.bool_)
    for row_index, row_metadata in enumerate(metadata):
        for channel_index, channel in enumerate(CHANNELS):
            if channel == "full_observation" and deterministic[row_index]:
                raw[row_index, channel_index] = 1.0
                calibrated[row_index, channel_index] = 1.0
                temperatures[row_index, channel_index] = 1.0
                calibrated_flags[row_index, channel_index] = True
                keys[row_index, channel_index] = "deterministic"
                continue
            mask = arrays["valid_score_masks"][row_index, channel_index]
            logits = arrays["score_mean_logprob"][row_index, channel_index][mask].astype(float).tolist()
            target_index = int(arrays["correct_candidate_indices"][row_index, channel_index])
            result = apply_recovery_calibration(
                logits, target_index=target_index, channel=channel,
                semantic_category=str(row_metadata["canonical_category"]),
                dataset=str(row_metadata["dataset"]), artifact=temperature_artifact,
            )
            if result.get("raw_probability") is None or result.get("calibrated_probability") is None:
                raise ValueError(f"Temperature artifact did not calibrate row {row_metadata['row_id']} channel {channel}")
            raw[row_index, channel_index] = float(result["raw_probability"])
            calibrated[row_index, channel_index] = float(result["calibrated_probability"])
            temperatures[row_index, channel_index] = float(result["temperature"])
            calibrated_flags[row_index, channel_index] = bool(result["calibrated"])
            keys[row_index, channel_index] = str(result.get("calibration_key") or "")
    if np.any(~np.isfinite(raw)) or np.any(~np.isfinite(calibrated)) or np.any(~calibrated_flags):
        raise ValueError("Compact calibrated labels are incomplete or non-finite")
    label_path = teacher_directory / f"shard_{shard_id:06d}.labels.npz"
    label_done_path = teacher_directory / f"shard_{shard_id:06d}.labels.done.json"
    label_arrays = {
        "row_ids": arrays["row_ids"], "raw_probabilities": raw,
        "calibrated_probabilities": calibrated, "temperatures": temperatures,
        "calibrated_flags": calibrated_flags, "deterministic_observation_flags": deterministic,
        "calibration_keys": keys, "channel_names": np.asarray(CHANNELS, dtype="U32"),
    }
    _atomic_bytes(label_path, _npz_bytes(label_arrays))
    label_done = {
        "format_version": RECOVERY_TEACHER_COMPACT_FORMAT_VERSION,
        "shard_id": shard_id, "teacher_done_sha256": sha256_file(done_path),
        "teacher_run_config_hash": done["run_config_hash"],
        "temperature_artifact_hash": temperature_artifact.get("artifact_hash") or stable_hash(temperature_artifact),
        "row_count": count, "labels_file": label_path.name,
        "labels_sha256": sha256_file(label_path), "labels_size_bytes": label_path.stat().st_size,
        "all_calibrated": True, "student_test_used_for_temperature_fit": False,
        "created_at": utc_now(),
    }
    _atomic_json(label_done_path, label_done)
    return label_done


def read_calibrated_label_shard(teacher_directory: Path, shard_id: int) -> dict[str, np.ndarray]:
    done_path = teacher_directory / f"shard_{shard_id:06d}.labels.done.json"
    done = json.loads(done_path.read_text(encoding="utf-8"))
    path = teacher_directory / done["labels_file"]
    if sha256_file(path) != done["labels_sha256"] or path.stat().st_size != done["labels_size_bytes"]:
        raise ValueError(f"Compact label checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as handle:
        arrays = {name: handle[name] for name in handle.files}
    if len(arrays["row_ids"]) != int(done["row_count"]):
        raise ValueError("Compact label row count mismatch")
    return arrays


def validate_calibrated_label_shard(
    teacher_directory: Path,
    shard_id: int,
    *,
    temperature_artifact_hash: str | None = None,
) -> dict[str, Any]:
    """Validate label provenance, checksum and exact Teacher row alignment."""
    failures: list[str] = []
    label_done_path = teacher_directory / f"shard_{shard_id:06d}.labels.done.json"
    teacher_done_path = teacher_directory / f"shard_{shard_id:06d}.done.json"
    if not label_done_path.is_file():
        return {"valid": False, "failures": ["labels_done_missing"]}
    try:
        done = json.loads(label_done_path.read_text(encoding="utf-8"))
        if temperature_artifact_hash and done.get("temperature_artifact_hash") != temperature_artifact_hash:
            failures.append("temperature_artifact_hash_mismatch")
        if not teacher_done_path.is_file() or done.get("teacher_done_sha256") != sha256_file(teacher_done_path):
            failures.append("teacher_done_sha256_mismatch")
        arrays = read_calibrated_label_shard(teacher_directory, shard_id)
        teacher = next(
            value for value in iter_teacher_shards(teacher_directory)
            if int(value["done"]["shard_id"]) == shard_id
        )
        if [str(value) for value in arrays["row_ids"]] != [str(value) for value in teacher["scores"]["row_ids"]]:
            failures.append("label_teacher_row_alignment_mismatch")
        if not bool(np.all(arrays["calibrated_flags"])):
            failures.append("incomplete_calibrated_labels")
        if not bool(np.all(np.isfinite(arrays["calibrated_probabilities"]))):
            failures.append("nonfinite_calibrated_labels")
    except (OSError, ValueError, KeyError, json.JSONDecodeError, StopIteration) as exc:
        failures.append(f"label_validation_error:{exc}")
        done = None
    return {"valid": not failures, "failures": failures, "done": done}
