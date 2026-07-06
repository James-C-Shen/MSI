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
        model_cfg: A ``ModelConfig`` instance (see ``te_msi.training.config``).
            All architecture hyperparameters are read from this object.
        freeze_backbone: If ``True``, backbone weights are frozen during training.
        device: Torch device or ``"auto"`` (for standalone use without config).
    """

    def __init__(
        self,
        model_cfg=None,          # ModelConfig (preferred)
        backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        d_model: int = 256,
        n_heads: int = 8,
        mlp_hidden_dim: int = 128,
        mlp_activation: str = "relu",
        mlp_dropout: float = 0.1,
        attn_dropout: float = 0.1,
        loss_type: str = "mse",
        huber_delta: float = 0.1,
        max_positions: int = 64,
        pos_encoding_type: str = "sinusoidal",
        freeze_backbone: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__()

        # If a ModelConfig is provided, use its values (override individual params)
        if model_cfg is not None:
            backbone_name = model_cfg.backbone_name
            d_model = model_cfg.d_model
            n_heads = model_cfg.n_heads
            mlp_hidden_dim = model_cfg.mlp_hidden_dim
            mlp_activation = model_cfg.mlp_activation
            mlp_dropout = model_cfg.mlp_dropout
            attn_dropout = model_cfg.attn_dropout
            loss_type = model_cfg.loss_type
            huber_delta = model_cfg.huber_delta
            max_positions = model_cfg.max_positions
            pos_encoding_type = model_cfg.pos_encoding_type

        self.d_model = d_model

        # Load backbone via HuggingFace transformers
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        transformer = AutoModel.from_pretrained(backbone_name)
        backbone = {"tokenizer": tokenizer, "transformer": transformer}

        self.task_encoder = TaskEncoder(
            backbone=backbone,
            d_model=d_model,
            freeze_backbone=freeze_backbone,
        )
        self.iu_encoder = IUEncoder(
            backbone=backbone,
            d_model=d_model,
            max_len=max_positions,
            freeze_backbone=freeze_backbone,
        )
        self.cross_attn = CrossAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=attn_dropout,
        )
        self.mlp_head = MLPHead(
            d_model=d_model,
            hidden_dim=mlp_hidden_dim,
            dropout=mlp_dropout,
            activation=mlp_activation,
        )

        # Loss function (configurable)
        if loss_type == "huber":
            self._loss_fn = nn.HuberLoss(delta=huber_delta, reduction="none")
        else:
            self._loss_fn = nn.MSELoss(reduction="none")

    # ------------------------------------------------------------------
    # Single-sample inference
    # ------------------------------------------------------------------

    def forward(
        self, task: Task, information_units: list[InformationUnit],
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict dependency scores for a single prompt.

        Args:
            task: Task specification.
            information_units: List of N InformationUnits.
            return_attention: If True, also return cross-attention weights.

        Returns:
            Tensor of shape ``(N,)``, or ``(scores, attn_weights)`` tuple.
        """
        task_emb = self.task_encoder(task)
        iu_embs, iu_mask = self.iu_encoder(information_units)
        task_aware, attn_weights = self.cross_attn(
            query=task_emb.unsqueeze(0),
            key=iu_embs.unsqueeze(0),
            value=iu_embs.unsqueeze(0),
        )
        scores = self.mlp_head(task_aware).squeeze(0)
        if return_attention:
            return scores, attn_weights.squeeze(0).squeeze(0)
        return scores

    # ------------------------------------------------------------------
    # Batch training step
    # ------------------------------------------------------------------

    def forward_batch(
        self,
        tasks: list[Task],
        units_batch: list[list[InformationUnit]],
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Batch training/inference step."""
        task_embs = self.task_encoder.forward_batch(tasks)
        iu_embs, iu_mask = self.iu_encoder.forward_batch(units_batch)

        task_aware, attn_weights = self.cross_attn(
            query=task_embs.unsqueeze(1),
            key=iu_embs,
            value=iu_embs,
            key_padding_mask=~iu_mask,
        )
        scores = self.mlp_head(task_aware)

        result: dict[str, torch.Tensor] = {
            "scores": scores,
            "attn_weights": attn_weights.squeeze(1),
            "iu_mask": iu_mask,
        }

        if labels is not None:
            labels = labels.to(scores.device)
            # Pad positions are 0.0 and masked out by iu_mask (also 0 for padding)
            loss_per_iu = self._loss_fn(scores, labels) * iu_mask.float()
            loss = loss_per_iu.sum() / iu_mask.float().sum().clamp(min=1)
            result["loss"] = loss

        return result

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def encode_task(self, task: Task) -> torch.Tensor:
        return self.task_encoder(task)

    def encode_ius(self, units: list[InformationUnit]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.iu_encoder(units)
