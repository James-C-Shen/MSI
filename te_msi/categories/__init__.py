"""Canonical semantic-category protocol for TE-MSI."""

from te_msi.categories.canonical import (
    CANONICAL_CATEGORIES,
    CATEGORY_ALIASES,
    NORMALIZER_VERSION,
    get_supported_categories,
    is_canonical_category,
    normalize_category_token,
    normalize_information_unit_category,
    normalize_information_units,
    normalize_semantic_category,
    summarize_category_normalization,
    validate_category_aliases,
)
from te_msi.categories.schemas import CategoryNormalizationConfig

__all__ = [
    "CANONICAL_CATEGORIES",
    "CATEGORY_ALIASES",
    "NORMALIZER_VERSION",
    "CategoryNormalizationConfig",
    "get_supported_categories",
    "is_canonical_category",
    "normalize_category_token",
    "normalize_information_unit_category",
    "normalize_information_units",
    "normalize_semantic_category",
    "summarize_category_normalization",
    "validate_category_aliases",
]
