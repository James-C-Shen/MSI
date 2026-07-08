"""Action definitions for TE-MSI information unit allocation.

Four fixed actions:
- LOCAL: keep information local only, not sent to cloud.
- ABSTRACT: upload a semantic abstract version to cloud.
- OBFUSCATE: upload an obfuscated/reduced-precision version to cloud.
- RETAIN: upload the original raw_content to cloud (preserved as-is).
"""

from __future__ import annotations

from enum import Enum


class InformationAction(str, Enum):
    """Actions for allocating an information unit between local and cloud.

    Uses str mixin so JSON serialization produces strings directly.
    """

    LOCAL = "local"
    ABSTRACT = "abstract"
    OBFUSCATE = "obfuscate"
    RETAIN = "retain"
