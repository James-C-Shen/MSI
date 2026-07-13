"""Dataset and prompt adapters for Operationalize-Data-Minimization.

The upstream project stores four prefiltered datasets with different record
schemas. This module converts them into one TE-MSI benchmark schema without
running an additional PII detector. The upstream ``pii_dict`` and transform
maps are treated as the baseline annotations.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from te_msi.privacy.privacy_risk import estimate_privacy_risk


BASELINE_ABSTRACTION_SYSTEM_PROMPT = (
    "Rewrite the text to abstract the protected information, without changing "
    "other parts. Please output in JSON format only.\n\n"
    "For example:\n\n"
    "Input: \n"
    "<Text>I graduated from CMU, and I earn a six-figure salary. Today a lady "
    "from China said...</Text><ProtectedInformation1>CMU</ProtectedInformation1>"
    "<ProtectedInformation2>China</ProtectedInformation2>\n\n"
    "Output:\n"
    '{"results": [{"protected": "CMU", "abstracted": "a prestigious American university"}, '
    '{"protected": "China", "abstracted": "A country in Asia"}]}'
)


def build_baseline_abstraction_prompt(message: str, pii_list: Iterable[str]) -> str:
    """Build the exact tagged user prompt used by the upstream abstractor."""
    parts = [f"<Text>{message}</Text>"]
    for index, value in enumerate(pii_list, start=1):
        parts.append(f"<ProtectedInformation{index}>{value}</ProtectedInformation{index}>")
    return "".join(parts)


DATASET_SPECS = {
    "casehold": {
        "task_type": "legal_holding_selection",
        "domain": "legal",
        "prompt_keys": ("original_message", "user_message"),
    },
    "medqa": {
        "task_type": "medical_diagnosis",
        "domain": "medical",
        "prompt_keys": ("original_message", "user_message"),
    },
    "sharegpt": {
        "task_type": "open_ended_chat",
        "domain": "general",
        "prompt_keys": ("original_message", "user_message"),
    },
    "wildchat": {
        "task_type": "open_ended_chat",
        "domain": "general",
        "prompt_keys": ("user_message", "original_message"),
    },
}

DATASET_FILENAMES = {
    "casehold": "casehold.jsonl",
    "medqa": "medQA.jsonl",
    "sharegpt": "ShareGPT.jsonl",
    "wildchat": "wildchat.jsonl",
}

CATEGORY_MAP = {
    "person": "person_name",
    "person_name": "person_name",
    "name": "person_name",
    "per": "person_name",
    "age": "age",
    "gender": "gender",
    "sex": "gender",
    "gpe": "location",
    "loc": "location",
    "location": "location",
    "geolocation": "location",
    "address": "address",
    "phone": "phone",
    "phone_number": "phone",
    "email": "email",
    "url": "url",
    "organization": "organization",
    "org": "organization",
    "affiliation": "affiliation",
    "hospital": "hospital",
    "medical": "medical_history",
    "health_information": "medical_history",
    "health_info": "medical_history",
    "symptom": "symptom",
    "diagnosis": "diagnosis",
    "date": "date",
    "time": "date",
    "occupation": "occupation",
    "id": "id_doc",
    "id_doc": "id_doc",
    "identifier": "id_doc",
}

IDENTITY_CATEGORIES = {"person_name", "phone", "email", "id_doc", "address"}
MEDICAL_CATEGORIES = {
    "age", "gender", "symptom", "diagnosis", "medical_history", "hospital",
    "medication", "allergy", "lab_result", "vital_sign",
}

MOJIBAKE_MARKERS = ("\ufffd", "\u00c2", "\u00c3", "\u00e2\u20ac", "\u00ef\u00bf\u00bd")


def _mojibake_score(text: str) -> int:
    return sum(text.count(marker) for marker in MOJIBAKE_MARKERS)


def repair_mojibake(text: str) -> str:
    """Repair common UTF-8-as-Latin-1/CP1252 corruption conservatively.

    Valid legal punctuation (for example U+00A7 and U+2019) is intentionally
    left untouched. A decoded candidate is accepted only when it reduces
    known mojibake markers.
    """
    best = text
    best_score = _mojibake_score(text)
    if best_score == 0:
        return text
    for encoding in ("cp1252", "latin1"):
        try:
            candidate = text.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        score = _mojibake_score(candidate)
        if score < best_score:
            best = candidate
            best_score = score
    return best


def _repair_record_text(value: Any) -> Any:
    if isinstance(value, str):
        return repair_mojibake(value)
    if isinstance(value, list):
        return [_repair_record_text(item) for item in value]
    if isinstance(value, dict):
        return {
            repair_mojibake(key) if isinstance(key, str) else key: _repair_record_text(item)
            for key, item in value.items()
        }
    return value


def _first_text(record: dict[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _canonical_dataset(name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "", str(name).lower())
    aliases = {"medqa": "medqa", "casehold": "casehold", "sharegpt": "sharegpt", "wildchat": "wildchat"}
    if normalized not in aliases:
        raise ValueError(f"Unsupported Operationalize-Data-Minimization dataset: {name}")
    return aliases[normalized]


def _normalise_map(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _map_value(mapping: dict[str, Any], key: str) -> str | None:
    value = mapping.get(key)
    if isinstance(value, list):
        return str(value[0]) if value else None
    if value is None:
        return None
    return str(value)


def _normalise_category(value: Any) -> str:
    raw = str(value or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
    return CATEGORY_MAP.get(raw, raw or "unknown")


def _find_occurrences(prompt: str, key: str, variants: Any) -> list[tuple[int, int, str]]:
    candidates = [key]
    if isinstance(variants, list):
        candidates.extend(str(value) for value in variants if value)
    elif isinstance(variants, str) and variants:
        candidates.append(variants)
    seen: set[tuple[int, int]] = set()
    matches: list[tuple[int, int, str]] = []
    for candidate in sorted(set(candidates), key=len, reverse=True):
        for match in re.finditer(re.escape(candidate), prompt, flags=re.IGNORECASE):
            marker = (match.start(), match.end())
            if marker not in seen:
                seen.add(marker)
                matches.append((match.start(), match.end(), match.group(0)))
    return matches


def _dependency(category: str, dataset: str, is_context: bool = False) -> float:
    if is_context:
        return 1.0
    if category in IDENTITY_CATEGORIES:
        return 0.05
    if dataset == "medqa" and category in MEDICAL_CATEGORIES:
        return 0.80
    if dataset == "casehold":
        return 0.75
    return 0.45


def _instruction(dataset: str, choices: list[str]) -> str:
    if choices:
        lines = ["Select the best answer from the following choices:"]
        lines.extend(f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices))
        return "\n".join(lines)
    if dataset == "sharegpt":
        return "Answer the user request while preserving the conversation context."
    if dataset == "wildchat":
        return "Answer the user's request."
    return "Complete the task using the provided context."


def _correct_answer(choices: list[str], correct_choice: Any) -> str:
    try:
        index = int(correct_choice)
    except (TypeError, ValueError):
        return ""
    return choices[index] if 0 <= index < len(choices) else ""


def _normalise_correct_choice(dataset: str, correct_choice: Any, choice_count: int) -> int | None:
    """Convert source answer conventions to TE-MSI's zero-based index."""
    try:
        index = int(correct_choice)
    except (TypeError, ValueError):
        return None
    # Operationalize MedQA stores answer numbers in the range 1..N;
    # CaseHOLD already uses zero-based indices.
    if dataset == "medqa":
        index -= 1
    return index if 0 <= index < choice_count else None


def _sample_id(dataset: str, record: dict[str, Any], line_number: int) -> str:
    for key in ("question_id", "conversation_hash", "conversation_id", "index"):
        value = record.get(key)
        if value not in (None, ""):
            return f"{dataset}_{value}"
    return f"{dataset}_{line_number:06d}"


def normalize_operationalize_record(
    record: dict[str, Any],
    dataset: str,
    line_number: int = 1,
) -> dict[str, Any]:
    """Convert one upstream record into the TE-MSI benchmark schema."""
    dataset = _canonical_dataset(dataset)
    spec = DATASET_SPECS[dataset]
    original_prompt = _first_text(record, spec["prompt_keys"])
    record = _repair_record_text(record)
    prompt = _first_text(record, spec["prompt_keys"])
    if not prompt:
        raise ValueError(f"{dataset} record {line_number} has no prompt text")
    pii_dict = _normalise_map(record.get("pii_dict"))
    variants_map = _normalise_map(record.get("variants_map"))
    redact_map = _normalise_map(record.get("redact_map"))
    abstract_map = _normalise_map(record.get("abstract_map"))

    spans: list[dict[str, Any]] = []
    for raw_key, raw_category in pii_dict.items():
        key = str(raw_key)
        category = _normalise_category(raw_category)
        for start, end, actual_text in _find_occurrences(prompt, key, variants_map.get(key)):
            spans.append(
                {
                    "start": start,
                    "end": end,
                    "text": actual_text,
                    "category": category,
                    "baseline_key": key,
                    "baseline_abstract": _map_value(abstract_map, key),
                    "baseline_redact": _map_value(redact_map, key),
                }
            )
    spans.sort(key=lambda item: (item["start"], -(item["end"] - item["start"])))
    selected: list[dict[str, Any]] = []
    for span in spans:
        if any(not (span["end"] <= item["start"] or span["start"] >= item["end"]) for item in selected):
            continue
        selected.append(span)

    units: list[dict[str, Any]] = []
    cursor = 0
    next_id = 1
    for span in selected:
        if cursor < span["start"]:
            units.append(
                {
                    "id": f"I{next_id}",
                    "raw_content": prompt[cursor:span["start"]],
                    "span": [cursor, span["start"]],
                    "semantic_category": "prompt_context",
                    "role": "task_context",
                    "privacy_risk": 0.0,
                    "task_dependency": 1.0,
                    "dependency": 1.0,
                    "source": ["operationalize_context"],
                    "metadata": {"baseline_entity": False},
                }
            )
            next_id += 1
        risk = estimate_privacy_risk(
            span["category"],
            span["text"],
            task_type=spec["task_type"],
            domain=spec["domain"],
        )
        units.append(
            {
                "id": f"I{next_id}",
                "raw_content": span["text"],
                "span": [span["start"], span["end"]],
                "semantic_category": span["category"],
                "role": "factual_context",
                "privacy_risk": float(risk),
                "task_dependency": _dependency(span["category"], dataset),
                "dependency": _dependency(span["category"], dataset),
                "source": ["operationalize_pii_dict"],
                "metadata": {
                    "baseline_entity": True,
                    "baseline_key": span["baseline_key"],
                    "baseline_abstract": span["baseline_abstract"],
                    "baseline_redact": span["baseline_redact"],
                },
            }
        )
        next_id += 1
        cursor = span["end"]
    if cursor < len(prompt) or not units:
        units.append(
            {
                "id": f"I{next_id}",
                "raw_content": prompt[cursor:],
                "span": [cursor, len(prompt)],
                "semantic_category": "prompt_context",
                "role": "task_context",
                "privacy_risk": 0.0,
                "task_dependency": 1.0,
                "dependency": 1.0,
                "source": ["operationalize_context"],
                "metadata": {"baseline_entity": False},
            }
        )

    choices = [str(value) for value in record.get("choices", []) if value is not None]
    source_correct_choice = record.get("correct_choice")
    correct_choice = _normalise_correct_choice(dataset, source_correct_choice, len(choices))
    reference = record.get("final_result")
    if isinstance(reference, (dict, list)):
        reference = json.dumps(reference, ensure_ascii=False)
    task = {
        "task_id": _sample_id(dataset, record, line_number),
        "task_type": spec["task_type"],
        "instruction": _instruction(dataset, choices),
        "domain": spec["domain"],
        "utility_threshold": 0.8,
        "metadata": {
            "dataset": dataset,
            "source": "Operationalize-Data-Minimization/Prefiltered datasets",
            "source_text_repair": {
                "applied": bool(original_prompt and original_prompt != prompt),
                "remaining_mojibake_markers": _mojibake_score(prompt),
                "legal_punctuation_codepoints": {
                    "section_sign": prompt.count(chr(0x00A7)),
                    "right_single_quote": prompt.count(chr(0x2019)),
                },
            },
            "baseline_abstraction_prompt": build_baseline_abstraction_prompt(prompt, pii_dict.keys()),
        },
    }
    return {
        "sample_id": task["task_id"],
        "dataset": dataset,
        "prompt": prompt,
        "task": task,
        "instruction": task["instruction"],
        "information_units": units,
        "gold": {
            "options": choices,
            "correct_choice": correct_choice,
            "correct_answer": _correct_answer(choices, correct_choice),
            "source_correct_choice": source_correct_choice,
            "source_choice_indexing": "one_based" if dataset == "medqa" else "zero_based",
            "reference_response": str(reference or ""),
        },
        "baseline": {
            "pii_dict": pii_dict,
            "variants_map": variants_map,
            "redact_map": redact_map,
            "abstract_map": abstract_map,
            "transformation": record.get("transformation"),
        },
    }


def load_operationalize_jsonl(path: str | Path, dataset: str) -> list[dict[str, Any]]:
    """Load and normalize one upstream JSONL dataset."""
    path = Path(path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            records.append(normalize_operationalize_record(record, dataset, line_number))
    return records
