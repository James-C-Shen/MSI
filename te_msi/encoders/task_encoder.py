"""Task encoder using HuggingFace transformers with mean pooling."""

from __future__ import annotations

import torch
import torch.nn as nn

from te_msi.schemas import Task


def _mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean pooling over token dimension, respecting attention mask."""
    mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    return (hidden_states * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1e-9)


class TaskEncoder(nn.Module):
    """Encodes a Task using a HuggingFace transformer + mean pooling + projection."""

    def __init__(
        self,
        backbone: dict | None = None,
        d_model: int = 256,
        freeze_backbone: bool = True,
        backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "auto",
    ) -> None:
        super().__init__()
        self._d_model = d_model

        if backbone is not None:
            self.tokenizer = backbone["tokenizer"]
            self.transformer = backbone["transformer"]
        else:
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(backbone_name)
            self.transformer = AutoModel.from_pretrained(backbone_name)

        hidden_dim = self.transformer.config.hidden_size
        self.proj = nn.Linear(hidden_dim, d_model)

        if freeze_backbone:
            for param in self.transformer.parameters():
                param.requires_grad = False

    @property
    def d_model(self) -> int:
        return self._d_model

    def forward(self, task: Task) -> torch.Tensor:
        return self.forward_batch([task])

    def forward_batch(self, tasks: list[Task]) -> torch.Tensor:
        texts = [f"{t.task_type} [SEP] {t.instruction}" for t in tasks]
        device = self.proj.weight.device
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(device)

        with torch.set_grad_enabled(not all(p.requires_grad is False
                                             for p in self.transformer.parameters())):
            outputs = self.transformer(**inputs)

        pooled = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
        return self.proj(pooled)
