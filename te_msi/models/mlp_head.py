"""MLP head: maps task-aware IU representations → scalar dependency scores."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPHead(nn.Module):
    """Two-layer MLP with sigmoid output for per-IU dependency prediction.

    Parameters:
        d_model: Input dimension from cross-attention.
        hidden_dim: Hidden layer width.
        dropout: Dropout probability.
        activation: Hidden activation (``"relu"`` or ``"gelu"``).
    """

    def __init__(
        self,
        d_model: int = 256,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        act_cls = nn.ReLU if activation == "relu" else nn.GELU

        self.layers = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            act_cls(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict dependency scores.

        Args:
            x: ``(..., d_model)``.

        Returns:
            Scores ``(...,)`` in ``[0, 1]``.
        """
        logits = self.layers(x).squeeze(-1)  # (...,)
        return self.sigmoid(logits)
