"""Action definitions for TE-MSI information allocation."""

from __future__ import annotations

from enum import Enum
from numbers import Number
import re
from typing import Any


class InformationAction(str, Enum):
    """Canonical information allocation actions.

    ``DISCLOSE`` is the public name of the terminal action.  ``RETAIN`` remains
    its serialization-compatible alias because existing artifacts store the
    value as ``"retain"``.
    """

    LOCAL = "local"
    ABSTRACT = "abstract"
    OBFUSCATE = "obfuscate"
    RETAIN = "retain"
    DISCLOSE = "retain"


LOCAL_ABSTRACT_DISCLOSE = (
    InformationAction.LOCAL,
    InformationAction.ABSTRACT,
    InformationAction.DISCLOSE,
)
LOCAL_OBFUSCATE_DISCLOSE = (
    InformationAction.LOCAL,
    InformationAction.OBFUSCATE,
    InformationAction.DISCLOSE,
)


# Quantitative semantic categories whose values should be generalized instead
# of semantically abstracted. Structured identifiers are intentionally absent:
# a phone, account, or document number is an identifier, not a numeric value.
NUMERIC_INFORMATION_CATEGORIES = frozenset(
    {
        "age",
        "date",
        "travel_date",
        "duration",
        "departure_time",
        "budget",
        "hotel_stars",
        "lab_result",
        "vital_sign",
        "income",
        "debt",
        "asset",
    }
)
NUMERIC_IDENTIFIER_CATEGORIES = frozenset(
    {"phone_number", "account_number", "id_doc"}
)

_NUMERIC_TYPE_NAMES = frozenset(
    {
        "numeric",
        "number",
        "integer",
        "int",
        "float",
        "double",
        "decimal",
        "quantity",
        "measurement",
        "amount",
        "currency",
        "percentage",
        "percent",
    }
)
_TYPE_TOKEN_SEPARATOR = re.compile(r"[\s\-/]+")


_INTEGER_ACTIONS = {
    0: InformationAction.LOCAL,
    1: InformationAction.ABSTRACT,
    2: InformationAction.OBFUSCATE,
    3: InformationAction.RETAIN,
}


def normalize_action(
    value: Any,
    default: InformationAction | None = None,
) -> InformationAction:
    """Normalize historical action encodings at an input boundary.

    Internally TE-MSI only carries :class:`InformationAction`.  ``cloud`` is
    accepted solely as a historical synonym for ``retain``.
    """

    if isinstance(value, InformationAction):
        return value
    if isinstance(value, bool):
        normalized: InformationAction | None = None
    elif isinstance(value, int):
        normalized = _INTEGER_ACTIONS.get(value)
    else:
        token = str(value).strip().lower()
        for prefix in ("informationaction.", "action."):
            if token.startswith(prefix):
                token = token[len(prefix):]
                break
        if token in {"cloud", "disclose"}:
            token = "retain"
        if token in {"0", "1", "2", "3"}:
            normalized = _INTEGER_ACTIONS[int(token)]
        else:
            try:
                normalized = InformationAction(token)
            except ValueError:
                normalized = None
    if normalized is not None:
        return normalized
    if default is not None:
        return normalize_action(default)
    raise ValueError(f"Unknown information action: {value!r}")


def action_value(value: Any) -> str:
    """Return the canonical lower-case serialization for an action."""

    return normalize_action(value).value


def _normalized_type_name(value: Any) -> str:
    return _TYPE_TOKEN_SEPARATOR.sub("_", str(value or "").strip().lower())


def is_numeric_information_unit(unit: dict[str, Any]) -> bool:
    """Return whether an IU represents a quantitative value.

    Explicit parser/type metadata takes precedence.  When it is absent, the
    canonical semantic category supplies the stable fallback.
    """

    metadata = unit.get("metadata") if isinstance(unit.get("metadata"), dict) else {}
    for container in (unit, metadata):
        if isinstance(container.get("is_numeric"), bool):
            return bool(container["is_numeric"])
        for key in ("value_type", "data_type", "information_type", "scalar_type"):
            if _normalized_type_name(container.get(key)) in _NUMERIC_TYPE_NAMES:
                return True

    raw = unit.get("raw_content", unit.get("text"))
    # Keep the category import local so the canonicalization layer does not
    # become part of the action module's import graph.
    from te_msi.categories import normalize_semantic_category

    category = normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", unit.get("label", "unknown"))),
        text=str(raw or ""),
    )
    if category in NUMERIC_IDENTIFIER_CATEGORIES:
        return False
    if isinstance(raw, Number) and not isinstance(raw, bool):
        return True
    return category in NUMERIC_INFORMATION_CATEGORIES


def action_branch_for_unit(
    unit: dict[str, Any],
) -> tuple[InformationAction, InformationAction, InformationAction]:
    """Return the IU's only legal Local -> transform -> Disclose branch."""

    if is_numeric_information_unit(unit):
        return LOCAL_OBFUSCATE_DISCLOSE
    return LOCAL_ABSTRACT_DISCLOSE
