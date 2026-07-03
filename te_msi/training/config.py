"""Configuration dataclasses for model architecture and training."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Model architecture hyperparameters.

    Mirrors ``configs/model.yaml``.
    """

    # Backbone
    backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    backbone_embedding_dim: int = 384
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
    pos_encoding_type: str = "sinusoidal"  # "sinusoidal" | "learned" | "none"
    max_positions: int = 64

    # Loss
    loss_type: str = "mse"  # "mse" | "huber"
    huber_delta: float = 0.1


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

    # Scheduler
    scheduler_type: str = "plateau"  # "plateau" | "cosine" | "none"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 3
    min_lr: float = 1e-7

    # Training loop
    epochs: int = 50
    batch_size: int = 16
    grad_clip_norm: float = 1.0
    early_stop_patience: int = 10
    early_stop_metric: str = "val_loss"

    # Data
    val_split: float = 0.2
    num_workers: int = 0
    seed: int = 42

    # Logging
    log_interval: int = 10
    checkpoint_dir: str = "checkpoints"
    save_best_only: bool = True

    # Hardware
    device: str = "auto"
    mixed_precision: bool = False
