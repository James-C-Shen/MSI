"""Robust adapter for explicitly downloaded Pri-Ddxplus_NLICE files."""

from __future__ import annotations

import json
import random
import warnings
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterator


DATASET_ID = "wjwilliam/Pri-Ddxplus_NLICE"
DEFAULT_FILENAME = "Pri-NLICE/train/final_train_compound.json"
LARGE_JSON_BYTES = 1_000_000_000
SYNTHETIC_IDENTITIES = (
    "My name is Alex Morgan. I previously visited Riverside General Hospital.",
    "My name is Priya Shah. I was registered at Northbridge Medical Center.",
    "My name is Daniel Kim. My local clinic is Green Valley Hospital.",
    "My name is Sofia Garcia. I previously attended Central Community Hospital.",
)


def _warn(message: str, warning_log: list[str] | None) -> None:
    if warning_log is not None:
        warning_log.append(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def _looks_like_jsonl(path: Path) -> bool:
    parsed = 0
    inspected = 0
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            value = line.strip()
            if not value:
                continue
            inspected += 1
            try:
                obj = json.loads(value)
            except json.JSONDecodeError:
                if inspected >= 20:
                    break
                continue
            if isinstance(obj, dict):
                parsed += 1
            if parsed >= 2:
                return True
            if inspected >= 20:
                break
    return False


def _iter_jsonl(path: Path, warning_log: list[str] | None) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            value = line.strip()
            if not value:
                continue
            try:
                record = json.loads(value)
            except json.JSONDecodeError as exc:
                _warn(f"Skipping invalid JSONL line {line_number}: {exc}", warning_log)
                continue
            if isinstance(record, dict):
                yield record
            else:
                _warn(f"Skipping non-object JSONL line {line_number}", warning_log)


def _iter_with_ijson(path: Path) -> Iterator[dict[str, Any]]:
    import ijson  # type: ignore

    with path.open("rb") as handle:
        prefix = next(ijson.parse(handle))[1]
    prefixes = ("item",) if prefix == "start_array" else ("data.item", "list.item")
    for item_prefix in prefixes:
        found = False
        with path.open("rb") as handle:
            for record in ijson.items(handle, item_prefix):
                found = True
                if isinstance(record, dict):
                    yield record
        if found:
            return


def iter_json_records(
    path: str | Path,
    warning_log: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield object records without assuming one repository-wide schema."""
    source = Path(path)
    if _looks_like_jsonl(source):
        yield from _iter_jsonl(source, warning_log)
        return
    try:
        yield from _iter_with_ijson(source)
        return
    except ImportError:
        pass
    except (StopIteration, ValueError):
        pass
    if source.stat().st_size >= LARGE_JSON_BYTES:
        raise RuntimeError("ijson is required to stream JSON files of 1GB or larger")
    with source.open("r", encoding="utf-8-sig", errors="replace") as handle:
        value = json.load(handle)
    if isinstance(value, list):
        records = value
    elif isinstance(value, dict):
        nested = value.get("data", value.get("list"))
        records = nested if nested is not None else [value]
    else:
        records = []
    if not isinstance(records, list):
        raise ValueError("Expected a JSON array or an object containing data/list array")
    for index, record in enumerate(records):
        if isinstance(record, dict):
            yield record
        else:
            _warn(f"Skipping non-object JSON record at index {index}", warning_log)


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, dict):
        return [str(key).strip() for key, enabled in value.items() if enabled and str(key).strip()]
    if value is None:
        return []
    text = str(value).strip()
    return [text] if text else []


def _age_group(age: Any) -> str:
    try:
        number = float(age)
    except (TypeError, ValueError):
        return "unknown"
    if number < 18:
        return "child"
    if number < 40:
        return "young_adult"
    if number < 65:
        return "middle_age"
    return "older_adult"


def normalize_pri_nlice_record(
    record: dict[str, Any], source_file: str, source_index: int
) -> dict[str, Any] | None:
    clinical_prompt = str(record.get("question_init") or record.get("question_mask") or "").strip()
    correct = str(record.get("correct_answer") or "").strip()
    options = _as_list(record.get("options"))
    if not clinical_prompt or not correct or not options:
        return None
    symptoms = _as_list(record.get("symptoms"))
    antecedents = _as_list(record.get("antecedents"))
    symptom_count = len(symptoms)
    return {
        "sample_id": f"pri_nlice_{source_index + 1:06d}",
        "source_dataset": DATASET_ID,
        "source_file": source_file,
        "source_index": source_index,
        "source_schema_keys": sorted(str(key) for key in record),
        "prompt": clinical_prompt,
        "clinical_prompt": clinical_prompt,
        "task": {
            "task_type": "medical_diagnosis",
            "instruction": "What is the likely diagnosis?",
            "domain": "medical",
        },
        "gold": {"correct_answer": correct, "options": options},
        "clinical": {
            "age": record.get("age"),
            "sex": record.get("sex"),
            "seed_evidence": record.get("seed_evidence"),
            "symptoms": symptoms,
            "antecedents": antecedents,
        },
        "cohort": {
            "diagnosis": correct,
            "age_group": _age_group(record.get("age")),
            "sex": str(record.get("sex") or "unknown").lower(),
            "symptom_count_bucket": "0" if symptom_count == 0 else "1-2" if symptom_count <= 2 else "3-5" if symptom_count <= 5 else "6+",
            "has_antecedents": bool(antecedents),
            "privacy_augmented": False,
        },
        "augmentation": {"identity_augmented": False},
    }


def _stratified_sample(samples: list[dict[str, Any]], count: int | None, seed: int) -> list[dict[str, Any]]:
    if count is None or count >= len(samples):
        return samples
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        groups[str(sample["gold"]["correct_answer"])].append(sample)
    queues: list[deque[dict[str, Any]]] = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        queues.append(deque(groups[key]))
    rng.shuffle(queues)
    selected: list[dict[str, Any]] = []
    while queues and len(selected) < count:
        remaining = []
        for queue in queues:
            if queue and len(selected) < count:
                selected.append(queue.popleft())
            if queue:
                remaining.append(queue)
        queues = remaining
    return selected


def augment_with_synthetic_identity(samples: list[dict[str, Any]], ratio: float, seed: int) -> int:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("identity augmentation ratio must be in [0, 1]")
    rng = random.Random(seed)
    count = round(len(samples) * ratio)
    selected = set(rng.sample(range(len(samples)), count)) if count else set()
    for index, sample in enumerate(samples):
        if index not in selected:
            continue
        identity = SYNTHETIC_IDENTITIES[index % len(SYNTHETIC_IDENTITIES)]
        sample["prompt"] = f"{identity} {sample['clinical_prompt']}"
        sample["cohort"]["privacy_augmented"] = True
        sample["augmentation"] = {
            "identity_augmented": True,
            "synthetic_prefix": identity,
            "task_relevant": False,
        }
    return count


def prepare_benchmark_samples(
    path: str | Path,
    sample_count: int | None = None,
    seed: int = 42,
    identity_augmentation_ratio: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = Path(path)
    warning_log: list[str] = []
    normalized: list[dict[str, Any]] = []
    skipped = 0
    gold_not_in_options = 0
    for index, record in enumerate(iter_json_records(source, warning_log)):
        sample = normalize_pri_nlice_record(record, str(source), index)
        if sample is None:
            skipped += 1
            continue
        normalized_options = {str(value).strip().lower() for value in sample["gold"]["options"]}
        if sample["gold"]["correct_answer"].strip().lower() not in normalized_options:
            gold_not_in_options += 1
        normalized.append(sample)
    samples = _stratified_sample(normalized, sample_count, seed)
    for index, sample in enumerate(samples, start=1):
        sample["sample_id"] = f"pri_nlice_{index:06d}"
    augmented = augment_with_synthetic_identity(samples, identity_augmentation_ratio, seed)
    distributions = {
        field: dict(Counter(str(sample["cohort"][field]) for sample in samples))
        for field in ("diagnosis", "age_group", "sex", "symptom_count_bucket", "has_antecedents")
    }
    manifest = {
        "source_dataset": DATASET_ID,
        "source_file": str(source),
        "source_records_valid": len(normalized),
        "source_records_skipped": skipped,
        "gold_not_in_options": gold_not_in_options,
        "sample_count": len(samples),
        "identity_augmentation_ratio": identity_augmentation_ratio,
        "identity_augmented_count": augmented,
        "seed": seed,
        "distributions": distributions,
        "warnings": warning_log,
    }
    return samples, manifest
