"""Top-level dependency prediction model.

Composes TaskEncoder + IUEncoder + CrossAttention + MLPHead into a single
learnable ``nn.Module``.

Architecture (Chapter 3.3):
    Task → TaskEncoder → task_embedding
    IUs → IUEncoder → iu_embeddings (with positional encoding)
    CrossAttention(Q=task, K=IUs, V=IUs) → task-aware IU reps
    MLPHead → dependency scores ∈ [0, 1]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from te_msi.encoders.iu_encoder import IUEncoder
from te_msi.encoders.task_encoder import TaskEncoder
from te_msi.models.cross_attention import CrossAttention
from te_msi.models.mlp_head import MLPHead
from te_msi.schemas import InformationUnit, Task


class DependencyModel(nn.Module):
    """Learned task-dependency model.

    Replaces the old rule-based ``RuleBasedTaskSemanticParser`` with a neural
    network that learns ``P(IU is necessary | Task)`` from Shapley-style
    supervision.

    Parameters:
        backbone_name: SentenceTransformer model id shared by both encoders.
        d_model: Internal representation dimension.
        n_heads: Cross-attention heads.
        mlp_hidden_dim: MLP hidden layer size.
        dropout: Dropout rate.
        freeze_backbone: If ``True``, backbone weights are not updated.
        device: Torch device or ``"auto"``.
    """

    def __init__(
        self,
        backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        d_model: int = 256,
        n_heads: int = 8,
        mlp_hidden_dim: int = 128,
        dropout: float = 0.1,
        freeze_backbone: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__()

        # Trace to file (Windows stdout may be lost on crash)
        import sys
        _trace = open("build_trace.txt", "w")

        _trace.write("A: starting super().__init__\n"); _trace.flush()
        _trace.write("B: importing SentenceTransformer\n"); _trace.flush()
        from sentence_transformers import SentenceTransformer

        _trace.write("C: loading backbone\n"); _trace.flush()
        backbone = SentenceTransformer(backbone_name, device="cpu")

        _trace.write("D: building TaskEncoder\n"); _trace.flush()
        self.task_encoder = TaskEncoder(
            backbone=backbone,
            d_model=d_model,
            freeze_backbone=freeze_backbone,
        )
        _trace.write("E: building IUEncoder\n"); _trace.flush()
        self.iu_encoder = IUEncoder(
            backbone=backbone,
            d_model=d_model,
            freeze_backbone=freeze_backbone,
        )
        _trace.write("F: building CrossAttention+MLP\n"); _trace.flush()
        self.cross_attn = CrossAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.mlp_head = MLPHead(
            d_model=d_model,
            hidden_dim=mlp_hidden_dim,
            dropout=dropout,
        )

        _trace.write("G: done\n"); _trace.flush()
        _trace.close()

        self.d_model = d_model
        self._loss_fn = nn.MSELoss(reduction="none")

    # ------------------------------------------------------------------
    # Single-sample inference (clean API)
    # ------------------------------------------------------------------

    def forward(
        self, task: Task, information_units: list[InformationUnit]
    ) -> torch.Tensor:
        """Predict dependency scores for a single prompt.

        Args:
            task: Task specification.
            information_units: List of N InformationUnits.

        Returns:
            Tensor of shape ``(N,)`` with values in ``[0, 1]``.
        """
        task_emb = self.task_encoder(task)  # (1, d)
        iu_embs, iu_mask = self.iu_encoder(information_units)  # (N, d), (N,)
        task_aware, _attn = self.cross_attn(
            query=task_emb.unsqueeze(0),  # (1, 1, d)
            key=iu_embs.unsqueeze(0),  # (1, N, d)
            value=iu_embs.unsqueeze(0),
        )
        scores = self.mlp_head(task_aware)  # (1, N)
        return scores.squeeze(0)  # (N,)

    # ------------------------------------------------------------------
    # Batch training step
    # ------------------------------------------------------------------

    def forward_batch(
        self,
        tasks: list[Task],
        units_batch: list[list[InformationUnit]],
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Batch training/inference step.

        Args:
            tasks: B Task objects.
            units_batch: B lists of IU objects.
            labels: ``(B, max_N)`` ground-truth dependency scores, or None.

        Returns:
            Dict with keys ``"scores"``, ``"attn_weights"``, ``"iu_mask"``,
            and ``"loss"`` (if labels provided).
        """
        task_embs = self.task_encoder.forward_batch(tasks)  # (B, d)
        iu_embs, iu_mask = self.iu_encoder.forward_batch(units_batch)  # (B, N, d), (B, N)

        task_aware, attn_weights = self.cross_attn(
            query=task_embs.unsqueeze(1),  # (B, 1, d)
            key=iu_embs,
            value=iu_embs,
            key_padding_mask=~iu_mask,  # True where padded
        )
        scores = self.mlp_head(task_aware)  # (B, N)

        result: dict[str, torch.Tensor] = {
            "scores": scores,
            "attn_weights": attn_weights.squeeze(1),  # (B, N)
            "iu_mask": iu_mask,
        }

        if labels is not None:
            labels = labels.to(scores.device)
            loss_per_iu = self._loss_fn(scores, labels)  # (B, N)
            loss = (loss_per_iu * iu_mask.float()).sum() / iu_mask.float().sum().clamp(min=1)
            result["loss"] = loss

        return result

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def encode_task(self, task: Task) -> torch.Tensor:
        """Encode a single task. Returns ``(1, d_model)``."""
        return self.task_encoder(task)

    def encode_ius(
        self, units: list[InformationUnit]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a single list of IUs. Returns ``(N, d_model)``, ``(N,)`` mask."""
        return self.iu_encoder(units)
