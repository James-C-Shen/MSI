"""Backward-compatible imports for the project-wide category normalizer."""

from __future__ import annotations

from typing import Any

from te_msi.categories.canonical import (
    CATEGORY_ALIASES,
    normalize_information_unit_category,
    normalize_semantic_category,
)


# Compatibility names: all three reference the one shared mapping object.
# New code should import CATEGORY_ALIASES from te_msi.categories directly.
TRAVEL_CATEGORY_NORMALIZATION_MAP = CATEGORY_ALIASES
CATEGORY_NORMALIZATION_MAP = CATEGORY_ALIASES
MEDICAL_CATEGORY_NORMALIZATION_MAP = CATEGORY_ALIASES


def normalize_iu_category(
    category: Any,
    text: str | None = None,
    task_type: str | None = None,
    domain: str | None = None,
    strict: bool = False,
) -> str:
    """Compatibility wrapper around :func:`normalize_semantic_category`."""

    return normalize_semantic_category(
        category,
        text=text,
        task_type=task_type,
        domain=domain,
        strict=strict,
    )


def normalize_unit_category(
    unit: Any,
    task_type: str | None = None,
    domain: str | None = None,
    strict: bool = False,
) -> None:
    """Normalize a mutable InformationUnit-like object in place."""

    normalize_information_unit_category(
        unit,
        task_type=task_type,
        domain=domain,
        strict=strict,
        copy_unit=False,
    )
