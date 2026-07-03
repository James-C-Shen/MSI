"""Cross-attention module: task embedding attends over IU embeddings.

Query = Task, Key = IUs, Value = IUs.

This models "how the task attends to each information unit" as described
in Chapter 3.3.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    """Multi-head cross-attention with residual connection and layer norm.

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
            - *output*: Task-aware IU representations ``(B, N, d_model)``.
            - *attn_weights*: Attention distribution ``(B, 1, N)``.
        """
        attn_out, attn_weights = self.attn(
            query=query,
            key=key,
            value=value,
            key_padding_mask=key_padding_mask,
        )
        # Residual: add value (original IU embeddings) + dropout(attn_out), then norm
        residual = self.dropout(attn_out) + value
        output = self.norm(residual)
        return output, attn_weights
