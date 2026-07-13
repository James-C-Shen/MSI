"""Information Unit encoder using HuggingFace transformers with mean pooling."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from te_msi.categories import normalize_semantic_category
from te_msi.schemas import InformationUnit
from te_msi.encoders.task_encoder import _mean_pool


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding with learnable scale/bias."""

    def __init__(self, d_model: int, max_len: int = 64) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pe = self.pe[: x.size(-2), :]
        return x + self.scale * pe + self.bias


class IUEncoder(nn.Module):
    """Encodes IUs using a HuggingFace transformer + mean pooling + projection."""

    def __init__(
        self,
        backbone: dict | None = None,
        d_model: int = 256,
        max_len: int = 64,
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
        self.pos_encoding = PositionalEncoding(d_model, max_len)

        if freeze_backbone:
            for param in self.transformer.parameters():
                param.requires_grad = False

    @property
    def d_model(self) -> int:
        return self._d_model

    def forward(self, units: list[InformationUnit]) -> tuple[torch.Tensor, torch.Tensor]:
        emb, mask = self.forward_batch([units])
        return emb[0], mask[0]

    def forward_batch(self, units_batch: list[list[InformationUnit]]) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(units_batch)
        lengths = [len(seq) for seq in units_batch]
        max_N = max(lengths) if lengths else 1

        flat_texts: list[str] = []
        for seq in units_batch:
            for unit in seq:
                category = normalize_semantic_category(unit.semantic_category, text=unit.raw_content)
                flat_texts.append(f"{category}: {unit.text}")

        if not flat_texts:
            emb = torch.zeros(B, max_N, self.d_model)
            mask = torch.zeros(B, max_N, dtype=torch.bool)
            return emb, mask

        device = self.proj.weight.device
        inputs = self.tokenizer(
            flat_texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(device)

        with torch.set_grad_enabled(not all(p.requires_grad is False
                                             for p in self.transformer.parameters())):
            outputs = self.transformer(**inputs)

        pooled = _mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
        flat_embeddings = self.proj(pooled)  # (total_N, d_model)

        emb = torch.zeros(B, max_N, self.d_model, device=device)
        mask = torch.zeros(B, max_N, dtype=torch.bool, device=device)
        offset = 0
        for b, n in enumerate(lengths):
            if n == 0:
                continue
            emb[b, :n] = flat_embeddings[offset: offset + n]
            mask[b, :n] = True
            offset += n

        emb = self.pos_encoding(emb)
        return emb, mask
