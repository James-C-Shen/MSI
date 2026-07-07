"""Post-inference calibration for dependency predictions."""

from __future__ import annotations


IDENTITY_CAP: dict[str, float] = {
    "person_name": 0.05,
    "phone": 0.05,
    "address": 0.08,
    "id_doc": 0.05,
}

IDENTITY_REQUIRED_PATTERNS = (
    "use my passport",
    "need my passport",
    "passport required",
    "use my id",
    "need my id",
    "id required",
    "book using my passport",
    "for booking is passport",
    "for booking is my passport",
)


def task_requires_identity(prompt: str, task_type: str | None = None) -> bool:
    """Return True only when identity data is explicitly required by the task."""
    del task_type
    text = prompt.lower()
    return any(pattern in text for pattern in IDENTITY_REQUIRED_PATTERNS)


def apply_post_inference_calibration(
    category: str,
    dependency: float,
    prompt: str,
    task_type: str | None = None,
) -> float:
    """Apply small post-inference caps without changing non-identity slots."""
    value = float(dependency)
    if category in IDENTITY_CAP and not task_requires_identity(prompt, task_type):
        value = min(value, IDENTITY_CAP[category])
    return round(max(0.0, min(1.0, value)), 4)

