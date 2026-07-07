"""Dataset split helpers."""

from __future__ import annotations

import random
import warnings


def split_records(
    records: list,
    val_split: float = 0.2,
    split_mode: str = "random",
    seed: int = 42,
) -> tuple[list, list]:
    """Split records randomly or by template_id."""
    if not records:
        return [], []
    rng = random.Random(seed)
    if split_mode == "template":
        if not all(isinstance(record, dict) and "template_id" in record for record in records):
            warnings.warn("template split requested but template_id missing; falling back to random split")
            split_mode = "random"
        else:
            by_template: dict[str, list] = {}
            for record in records:
                by_template.setdefault(str(record["template_id"]), []).append(record)
            template_ids = list(by_template)
            rng.shuffle(template_ids)
            val_count = max(1, int(round(len(template_ids) * val_split)))
            val_templates = set(template_ids[:val_count])
            train = [record for tid in template_ids if tid not in val_templates for record in by_template[tid]]
            val = [record for tid in template_ids if tid in val_templates for record in by_template[tid]]
            return train, val

    shuffled = list(records)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_split)))
    return shuffled[val_count:], shuffled[:val_count]

