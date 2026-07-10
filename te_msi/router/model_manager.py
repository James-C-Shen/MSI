"""Cached loading and prediction for domain-specific dependency models."""

from __future__ import annotations

from pathlib import Path

import torch

from te_msi.models.dependency_model import DependencyModel
from te_msi.router.model_registry import DomainModelConfig, ensure_checkpoint_exists


class DependencyModelManager:
    """Load dependency checkpoints lazily and cache them by path."""

    def __init__(self, backbone_path: str, device: str = "cpu") -> None:
        self.backbone_path = backbone_path
        self.device = device
        self._models: dict[str, DependencyModel] = {}
        self.model_load_count = 0

    def load_model(self, domain_config: DomainModelConfig) -> DependencyModel:
        """Load or return the cached model for a domain config."""
        ensure_checkpoint_exists(domain_config)
        checkpoint_path = str(Path(domain_config.checkpoint_path))
        if checkpoint_path in self._models:
            return self._models[checkpoint_path]

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        state = checkpoint["model_state_dict"]
        d_model = state["task_encoder.proj.weight"].shape[0]
        model = DependencyModel(
            backbone_name=self.backbone_path,
            d_model=d_model,
            device=self.device,
        )
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        self._models[checkpoint_path] = model
        self.model_load_count += 1
        return model

    @torch.no_grad()
    def predict(self, domain_config: DomainModelConfig, task, information_units: list):
        """Predict dependency scores and attention weights."""
        model = self.load_model(domain_config)
        return model(task, information_units, return_attention=True)
