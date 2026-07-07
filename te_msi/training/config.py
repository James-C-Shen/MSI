"""Configuration dataclasses for model architecture and training."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Model architecture hyperparameters.

    Mirrors ``configs/model.yaml``.
    """

    # Backbone
    backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    freeze_backbone: bool = True
    max_seq_length: int = 512

    # Projection
    d_model: int = 256

    # Cross-attention
    n_heads: int = 8
    attn_dropout: float = 0.1

    # MLP head
    mlp_hidden_dim: int = 128
    mlp_dropout: float = 0.1
    mlp_activation: str = "relu"

    # Position encoding
    pos_encoding_type: str = "sinusoidal"
    max_positions: int = 64

    # Loss
    loss_type: str = "mse"
    huber_delta: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if not 0.0 <= self.attn_dropout <= 1.0:
            raise ValueError(f"attn_dropout must be in [0,1], got {self.attn_dropout}")
        if not 0.0 <= self.mlp_dropout <= 1.0:
            raise ValueError(f"mlp_dropout must be in [0,1], got {self.mlp_dropout}")
        if self.mlp_activation not in ("relu", "gelu"):
            raise ValueError(f"mlp_activation must be 'relu' or 'gelu', got {self.mlp_activation}")
        if self.loss_type not in ("mse", "huber"):
            raise ValueError(f"loss_type must be 'mse' or 'huber', got {self.loss_type}")


@dataclass
class TrainConfig:
    """Training hyperparameters.

    Mirrors ``configs/train.yaml``.
    """

    # Optimizer
    lr_backbone: float = 1e-5
    lr_projection: float = 5e-5
    lr_head: float = 1e-4
    weight_decay: float = 0.01

    # Warmup
    warmup_epochs: int = 3
    warmup_start_lr: float = 1e-6

    # Scheduler
    scheduler_type: str = "plateau"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 3
    min_lr: float = 1e-7

    # Training loop
    epochs: int = 50
    batch_size: int = 16
    grad_accumulation_steps: int = 1  # gradient accumulation steps
    grad_clip_norm: float = 1.0
    early_stop_patience: int = 10
    early_stop_metric: str = "val_loss"

    # Data
    val_split: float = 0.2
    iu_dropout: float = 0.0   # probability of dropping an IU during training
    num_workers: int = 0
    seed: int = 42

    # Logging
    log_interval: int = 10
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "best_model.pt"
    save_best_only: bool = True

    # Hardware
    device: str = "auto"
    mixed_precision: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.val_split < 1.0:
            raise ValueError(f"val_split must be in (0,1), got {self.val_split}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.warmup_epochs >= self.epochs:
            raise ValueError(
                f"warmup_epochs ({self.warmup_epochs}) must be < epochs ({self.epochs})"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.grad_clip_norm < 0:
            raise ValueError(f"grad_clip_norm must be >= 0, got {self.grad_clip_norm}")

