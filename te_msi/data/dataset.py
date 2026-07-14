"""Dataset and data structures for dependency prediction training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from te_msi.categories import normalize_information_units
from te_msi.schemas import InformationUnit, Task


@dataclass
class DatasetRecord:
    """One training example.

    Attributes:
        task: Task specification.
        prompt: Original raw prompt text.
        information_units: Parsed IUs.
        dependency_labels: Ground-truth dependency scores (Shapley-normalised),
            one per IU, values in ``[0, 1]``.
    """

    task: Task
    prompt: str
    information_units: list[InformationUnit]
    dependency_labels: list[float]

    def __post_init__(self) -> None:
        if len(self.information_units) != len(self.dependency_labels):
            raise ValueError(
                f"Mismatch: {len(self.information_units)} IUs vs "
                f"{len(self.dependency_labels)} labels"
            )


class DependencyDataset(Dataset):
    """PyTorch Dataset for task-dependency prediction.

    Loads JSONL files where each line matches the format::

        {
          "task": {"task_id": "...", "task_type": "...", "instruction": "..."},
          "prompt": "raw text",
          "information_units": [
            {"uid": "u1", "text": "...", "category": "...", ...}
          ],
          "dependency_labels": [0.05, 0.88, ...]
        }
    """

    def __init__(self, records: list[DatasetRecord]) -> None:
        self.records = records

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_jsonl(cls, path: str | Path) -> DependencyDataset:
        """Load dataset from a JSONL file."""
        path = Path(path)
        records: list[DatasetRecord] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                task = Task(
                    task_id=obj["task"]["task_id"],
                    task_type=obj["task"]["task_type"],
                    instruction=obj["task"]["instruction"],
                    domain=obj["task"].get("domain"),
                )
                ius = [
                    InformationUnit(
                        uid=iu.get("uid", iu.get("id", f"u{idx+1}")),
                        text=iu.get("text", iu.get("raw_content", "")),
                        category=iu.get("semantic_category", iu.get("category", iu.get("label", "unknown"))),
                        start=iu.get("start", iu.get("span", [None])[0] if isinstance(iu.get("span"), list) and len(iu.get("span", [])) > 0 else None),
                        end=iu.get("end", iu.get("span", [None, None])[1] if isinstance(iu.get("span"), list) and len(iu.get("span", [])) > 1 else None),
                        role=iu.get("role"),
                        metadata=dict(iu.get("metadata") or {}),
                    )
                    for idx, iu in enumerate(obj["information_units"])
                ]
                ius = normalize_information_units(
                    ius,
                    domain=task.domain,
                    task_type=task.task_type,
                    copy_units=False,
                )
                labels = [float(v) for v in obj["dependency_labels"]]
                records.append(
                    DatasetRecord(
                        task=task,
                        prompt=obj["prompt"],
                        information_units=ius,
                        dependency_labels=labels,
                    )
                )
        return cls(records)

    @classmethod
    def from_dicts(cls, examples: list[dict]) -> DependencyDataset:
        """Build a dataset from a list of dicts (useful for testing)."""
        records: list[DatasetRecord] = []
        for obj in examples:
            task_data = obj["task"]
            task = Task(
                task_id=task_data["task_id"],
                task_type=task_data["task_type"],
                instruction=task_data["instruction"],
                domain=task_data.get("domain"),
            )
            ius = [
                InformationUnit(
                    uid=iu.get("uid", iu.get("id", f"u{idx+1}")),
                    text=iu.get("text", iu.get("raw_content", "")),
                    category=iu.get("semantic_category", iu.get("category", iu.get("label", "unknown"))),
                    start=iu.get("start"),
                    end=iu.get("end"),
                    role=iu.get("role"),
                    metadata=dict(iu.get("metadata") or {}),
                )
                for idx, iu in enumerate(obj["information_units"])
            ]
            ius = normalize_information_units(
                ius,
                domain=task.domain,
                task_type=task.task_type,
                copy_units=False,
            )
            labels = [float(v) for v in obj["dependency_labels"]]
            records.append(
                DatasetRecord(
                    task=task,
                    prompt=obj["prompt"],
                    information_units=ius,
                    dependency_labels=labels,
                )
            )
        return cls(records)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx]
        return {
            "task": record.task,
            "ius": record.information_units,
            "labels": torch.tensor(record.dependency_labels, dtype=torch.float32),
        }


def collate_fn(batch: list[dict]) -> dict:
    """Collate a batch of variable-length IU sequences.

    Tasks and IUs are kept as raw objects (the encoders handle them).
    Labels are padded to ``max_N`` with ``0.0`` (masked out during loss).

    Returns:
        ``{"tasks": [...], "ius_batch": [[...], ...], "labels": (B, max_N)}``
    """
    return _collate_impl(batch, iu_dropout=0.0)


def collate_fn_with_dropout(dropout_prob: float = 0.2):
    """Return a collate function that randomly drops IUs during training.

    This acts as data augmentation: the model learns to predict dependency
    even when some IUs are missing, aligning with the Shapley-style
    supervision philosophy.

    Args:
        dropout_prob: Probability of dropping each IU independently.
                      At least 1 IU is always kept per sample.

    Returns:
        A collate function suitable for ``DataLoader(collate_fn=...)``.
    """
    def _fn(batch):
        return _collate_impl(batch, iu_dropout=dropout_prob)
    return _fn


def _collate_impl(batch: list[dict], iu_dropout: float = 0.0) -> dict:
    import random

    tasks = []
    ius_batch: list[list] = []
    label_list: list[torch.Tensor] = []

    for item in batch:
        ius = item["ius"]
        labels = item["labels"]
        n = len(ius)

        # IU-level dropout (training augmentation)
        if iu_dropout > 0 and n > 1:
            keep_mask = [
                random.random() > iu_dropout for _ in range(n)
            ]
            if not any(keep_mask):
                keep_mask[random.randint(0, n - 1)] = True  # keep at least 1
            ius = [iu for iu, keep in zip(ius, keep_mask) if keep]
            labels = labels[torch.tensor(keep_mask, dtype=torch.bool)]

        tasks.append(item["task"])
        ius_batch.append(ius)
        label_list.append(labels)

    max_N = max(len(seq) for seq in ius_batch) if ius_batch else 1
    B = len(batch)
    labels = torch.zeros(B, max_N, dtype=torch.float32)
    for b, lab in enumerate(label_list):
        n = len(lab)
        if n > 0:
            labels[b, :n] = lab

    return {"tasks": tasks, "ius_batch": ius_batch, "labels": labels}
