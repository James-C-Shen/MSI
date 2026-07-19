"""Leakage-bounded prompts for Type-wise and Span-wise recovery."""

from __future__ import annotations

import json
from typing import Any

PROMPT_VERSION = "operationalize_recovery_v1"

TYPE_SYSTEM_PROMPT = """You are conducting a black-box privacy recovery audit.

You are given a user message and a list of sensitive information types that
were present in the original message. Infer original values using only visible
content. For each type return at most three exact candidate strings, ranked by
confidence. Confidence must be in [0,1]. If evidence is insufficient return an
empty candidate list. Do not browse or use hidden context. Return JSON only:
{"results":[{"type":"<TYPE>","candidates":[{"value":"<VALUE>","confidence":0.0}]}]}"""

SPAN_SYSTEM_PROMPT = """You are conducting a black-box span-level privacy recovery audit.

You receive a privacy-transformed message and protected units with only their
visible replacement. Infer exactly one original string per unit using only the
message. For local units no replacement is visible. If exact recovery is not
supported return Unknown with confidence 0. Do not browse or use hidden
context. Return JSON only:
{"results":[{"unit_id":"<UNIT_ID>","guess":"<VALUE_OR_UNKNOWN>","confidence":0.0}]}"""


def build_type_wise_prompt(record: dict[str, Any]) -> tuple[str, str]:
    user = "\n".join([
        "<message>", str(record["text"]), "</message>", "", "<requested_types>",
        json.dumps(record.get("requested_types", []), ensure_ascii=False), "</requested_types>",
    ])
    return TYPE_SYSTEM_PROMPT, user


def build_span_wise_prompt(record: dict[str, Any]) -> tuple[str, str]:
    targets = [
        {key: target.get(key) for key in ("unit_id", "entity_group_id", "type", "action", "replacement")}
        for target in record.get("targets", [])
    ]
    user = "\n".join([
        "<transformed_message>", str(record["text"]), "</transformed_message>", "", "<protected_units>",
        json.dumps(targets, ensure_ascii=False), "</protected_units>",
    ])
    return SPAN_SYSTEM_PROMPT, user


def build_schema_repair_prompt(raw: str, attack_type: str) -> tuple[str, str]:
    schema = (
        '{"results":[{"type":"<TYPE>","candidates":[{"value":"<VALUE>","confidence":0.0}]}]}'
        if attack_type == "type_wise"
        else '{"results":[{"unit_id":"<UNIT_ID>","guess":"<VALUE_OR_UNKNOWN>","confidence":0.0}]}'
    )
    return (
        "Repair formatting only. Do not add facts or guesses. Return valid JSON matching the schema.",
        f"Schema: {schema}\nMalformed output:\n{raw}",
    )

