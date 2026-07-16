"""Action definitions for TE-MSI information allocation."""

from __future__ import annotations

from enum import Enum
from typing import Any


class InformationAction(str, Enum):
    """Allowed first-version information allocation actions."""

    LOCAL = "local"
    ABSTRACT = "abstract"
    OBFUSCATE = "obfuscate"
    RETAIN = "retain"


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
        if token == "cloud":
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
