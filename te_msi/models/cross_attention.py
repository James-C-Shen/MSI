"""Cross-attention module: task embedding attends over IU embeddings.

Query = Task, Key = IUs, Value = IUs.

This models "how the task attends to each information unit" as described
in Chapter 3.3.  Each IU receives a *different* amount of task signal,
proportional to its attention weight — unlike the previous broadcast design
where every IU got the identical task-aware modulation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    """Multi-head cross-attention with per-IU gating.

    The task vector acts as a *single* query attending over N IUs.
    The resulting attention weights (interpretable!) are used to gate how
    much task signal each IU receives, producing truly per-IU task-aware
    representations.

    Parameters:
        d_model: Embedding dimension.
        n_heads: Number of attention heads.
        dropout: Dropout probability for attention weights.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        # Project the task-attended summary back to d_model for gating
        self.task_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-attention: task (query) attends over IUs (key/value).

        Args:
            query: Task embedding, ``(B, 1, d_model)``.
            key: IU embeddings, ``(B, N, d_model)``.
            value: IU embeddings, ``(B, N, d_model)``.
            key_padding_mask: ``(B, N)``, ``True`` for positions to ignore.

        Returns:
            ``(output, attn_weights)``:
            - *output*: Task-aware IU representations ``(B, N, d_model)``,
              each IU modulated by its attention weight.
            - *attn_weights*: Interpretable attention distribution ``(B, 1, N)``.
              ``attn_weights[b,0,i]`` = how much task *b* attends to IU *i*.
        """
        attn_out, attn_weights = self.attn(
            query=query,
            key=key,
            value=value,
            key_padding_mask=key_padding_mask,
        )
        # attn_out:      (B, 1, d) — task-attended summary (single vector)
        # attn_weights:  (B, 1, N) — per-IU attention distribution

        # Per-IU gating: each IU receives task signal proportional to attention
        # High attention → heavy task influence; low attention → keeps original embedding
        attn_w = attn_weights.squeeze(1).unsqueeze(-1)                 # (B, N, 1)
        task_signal = self.task_proj(self.dropout(attn_out)).expand(-1, key.size(1), -1)  # (B, N, d)

        # Gated residual: value + attention_weight * task_signal
        output = self.norm(value + attn_w * task_signal)               # (B, N, d)
        return output, attn_weights
