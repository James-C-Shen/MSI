"""Information Unit encoder: embeds a list of IUs into a sequence of vectors.

Uses a SentenceTransformer backbone (shared with :class:`TaskEncoder`) plus
a learnable positional encoding.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from te_msi.schemas import InformationUnit


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding with a trainable scale/bias.

    Parameters:
        d_model: Embedding dimension.
        max_len: Maximum number of positions to pre-compute.
    """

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
        """Add positional encoding to *x*.

        Args:
            x: ``(B, N, d_model)`` or ``(N, d_model)``.

        Returns:
            Tensor of same shape.
        """
        pe = self.pe[: x.size(-2), :]
        return x + self.scale * pe + self.bias


class IUEncoder(nn.Module):
    """Encodes a list of :class:`InformationUnit` objects into embeddings.

    Each IU is serialised as ``category: text``, encoded by the backbone,
    mean-pooled, and projected to ``d_model``. A learnable positional
    encoding adds sequence information.

    Parameters:
        backbone_name: HuggingFace / sentence-transformers model id.
        d_model: Output projection dimension.
        max_len: Maximum number of IUs per prompt (for position encoding).
        freeze_backbone: If ``True``, backbone weights are frozen.
        device: Torch device string or ``"auto"``.
    """

    def __init__(
        self,
        backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        d_model: int = 256,
        max_len: int = 64,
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
            native_dim = 384

        self.proj = nn.Linear(native_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def d_model(self) -> int:
        return self._d_model

    def forward(self, units: list[InformationUnit]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a single prompt's IUs → ``(N, d_model)``, ``(N,)`` mask."""
        emb, mask = self.forward_batch([units])
        return emb[0], mask[0]

    def forward_batch(
        self, units_batch: list[list[InformationUnit]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of IU sequences.

        Args:
            units_batch: List of B lists, each containing N_i IU objects.

        Returns:
            ``(embeddings, mask)`` where:
            - *embeddings*: ``(B, max_N, d_model)``
            - *mask*: ``(B, max_N)``, ``True`` for valid IUs.
        """
        B = len(units_batch)
        lengths = [len(seq) for seq in units_batch]
        max_N = max(lengths) if lengths else 1

        # Flatten all IUs into a single list for encoding
        flat_texts: list[str] = []
        for seq in units_batch:
            for unit in seq:
                flat_texts.append(f"{unit.category}: {unit.text}")

        if not flat_texts:
            # Edge case: all empty
            emb = torch.zeros(B, max_N, self.d_model)
            mask = torch.zeros(B, max_N, dtype=torch.bool)
            return emb, mask

        flat_embeddings = self.backbone.encode(
            flat_texts,
            convert_to_tensor=True,
            show_progress_bar=False,
            batch_size=len(flat_texts),
        )
        # Clone to escape inference_mode — allows autograd through proj.
        flat_embeddings = flat_embeddings.clone()
        if flat_embeddings.device != self.proj.weight.device:
            flat_embeddings = flat_embeddings.to(self.proj.weight.device)
        flat_embeddings = self.proj(flat_embeddings)  # (total_N, d_model)

        # Unflatten into padded tensor
        emb = torch.zeros(B, max_N, self.d_model, device=flat_embeddings.device)
        mask = torch.zeros(B, max_N, dtype=torch.bool, device=flat_embeddings.device)
        offset = 0
        for b, n in enumerate(lengths):
            if n == 0:
                continue
            emb[b, :n] = flat_embeddings[offset : offset + n]
            mask[b, :n] = True
            offset += n

        emb = self.pos_encoding(emb)
        return emb, mask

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
            return None
        return self._device_str
