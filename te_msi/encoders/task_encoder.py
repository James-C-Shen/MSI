"""Task encoder: embeds a Task specification into a fixed-size vector.

Uses a SentenceTransformer backbone shared with :class:`IUEncoder`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from te_msi.schemas import Task


class TaskEncoder(nn.Module):
    """Encodes a :class:`Task` into a single dense embedding vector.

    The task type and instruction are concatenated with a ``[SEP]`` token
    and encoded by a SentenceTransformer. Mean pooling over token
    embeddings produces a single vector, which is projected to ``d_model``.

    Parameters:
        backbone_name: HuggingFace / sentence-transformers model id.
        d_model: Output projection dimension.
        freeze_backbone: If ``True``, backbone weights are not updated
            during training.
        device: Torch device string or ``"auto"``.
    """

    def __init__(
        self,
        backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        d_model: int = 256,
        freeze_backbone: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__()
        self._d_model = d_model
        self._device_str = device

        self.backbone = self._load_backbone(backbone_name)
        try:
            native_dim = self.backbone.get_embedding_dimension()
        except AttributeError:
            native_dim = self.backbone.get_sentence_embedding_dimension()
        if native_dim is None:
            native_dim = 384  # all-MiniLM-L6-v2 default

        self.proj = nn.Linear(native_dim, d_model)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def d_model(self) -> int:
        return self._d_model

    def forward(self, task: Task) -> torch.Tensor:
        """Encode a single task → ``(1, d_model)``."""
        return self.forward_batch([task])

    def forward_batch(self, tasks: list[Task]) -> torch.Tensor:
        """Encode a batch of tasks → ``(B, d_model)``.

        Args:
            tasks: List of B task objects.

        Returns:
            Tensor of shape ``(B, d_model)``.
        """
        texts = [f"{t.task_type} [SEP] {t.instruction}" for t in tasks]
        embeddings = self.backbone.encode(
            texts,
            convert_to_tensor=True,
            show_progress_bar=False,
            batch_size=len(texts),
        )
        # The backbone runs in inference_mode — clone to allow autograd
        # through the projection layer.
        embeddings = embeddings.clone()
        if embeddings.device != self.proj.weight.device:
            embeddings = embeddings.to(self.proj.weight.device)
        return self.proj(embeddings)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _load_backbone(self, backbone_name: str):
        from sentence_transformers import SentenceTransformer

        device = self._resolve_device()
        if device is not None:
            return SentenceTransformer(backbone_name, device=device)
        return SentenceTransformer(backbone_name)

    def _resolve_device(self) -> str | None:
        if self._device_str == "auto":
            return None  # sentence-transformers will pick
        return self._device_str
