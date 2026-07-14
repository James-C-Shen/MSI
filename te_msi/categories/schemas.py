"""Configuration objects for semantic-category normalization."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CategoryNormalizationConfig:
    """Runtime controls for the canonical category boundary."""

    strict_category_normalization: bool = False
    max_unknown_rate: float = 0.01

    def validate(self) -> None:
        if not 0.0 <= self.max_unknown_rate <= 1.0:
            raise ValueError("max_unknown_rate must be between 0 and 1")
