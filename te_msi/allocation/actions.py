"""Action definitions for TE-MSI information allocation."""

from __future__ import annotations

from enum import Enum


class InformationAction(str, Enum):
    """Allowed first-version information allocation actions."""

    LOCAL = "local"
    ABSTRACT = "abstract"
    OBFUSCATE = "obfuscate"
    RETAIN = "retain"
