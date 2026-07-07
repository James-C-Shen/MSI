"""Training loop orchestrator for the DependencyModel."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from contextlib import contextmanager

from te_msi.data.dataset import DependencyDataset, collate_fn, collate_fn_with_dropout
from te_msi.evaluation.dependency_metrics import (
    hard_slot_recall,
    identity_suppression_accuracy,
    ndcg_at_k,
    spearman_corr,
    topk_recall,
)
from te_msi.models.dependency_model import DependencyModel
from te_msi.training.config import TrainConfig
from te_msi.training.metrics import compute_metrics


@contextmanager
def _null_context():
    yield


class Trainer:
    """Training loop with validation, checkpointing, and early stopping."""

    def __init__(
        self,
        model: DependencyModel,
        config: TrainConfig,
        device: str = "auto",
        model_cfg=None,  # saved in checkpoints for exact restoration
    ) -> None:
        self.model = model
        self.config = config
        self.model_cfg = model_cfg
        self.device = self._resolve_device(device)

        self.model.to(self.device)

        # Parameter groups with different learning rates
        self.optimizer = self._build_optimizer()
        self._build_scheduler()
        self.best_val_loss = float("inf")
        self.best_epoch = -1
        self._no_improve_count = 0
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_mse": [],
            "val_mae": [],
            "val_spearman": [],
            "val_ndcg@5": [],
            "val_topk_recall@5": [],
            "val_identity_suppression": [],
            "val_hard_slot_recall": [],
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        train_dataset: DependencyDataset,
        val_dataset: DependencyDataset | None = None,
    ) -> dict[str, list[float]]:
        """Run full training.

        Args:
            train_dataset: Training data.
            val_dataset: Validation data. If None, a random split from
                *train_dataset* is used.

        Returns:
            History dict mapping metric names to per-epoch lists.
        """
        cfg = self.config

        # Split if no val set provided
        if val_dataset is None:
            val_size = max(1, int(len(train_dataset) * cfg.val_split))
            train_size = len(train_dataset) - val_size
            generator = torch.Generator().manual_seed(cfg.seed)
            train_ds, val_ds = random_split(
                train_dataset, [train_size, val_size], generator=generator
            )
        else:
            train_ds = train_dataset
            val_ds = val_dataset

        train_collate = (
            collate_fn_with_dropout(cfg.iu_dropout)
            if getattr(cfg, "iu_dropout", 0.0) > 0
            else collate_fn
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=train_collate,
            num_workers=cfg.num_workers,
            drop_last=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=collate_fn,  # no dropout for validation
            num_workers=cfg.num_workers,
        )

        for epoch in range(1, cfg.epochs + 1):
            train_loss = self._train_epoch(train_loader, epoch)
            val_metrics = self.evaluate(val_loader)
            val_loss = val_metrics["mse"]

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_mse"].append(val_metrics["mse"])
            self.history["val_mae"].append(val_metrics["mae"])
            for key in (
                "spearman",
                "ndcg@5",
                "topk_recall@5",
                "identity_suppression",
                "hard_slot_recall",
            ):
                self.history[f"val_{key}"].append(val_metrics.get(key, 0.0))

            def _fmt_metric(value) -> str:
                return "N/A" if value is None else f"{value:.4f}"

            print(
                f"Epoch {epoch:3d}/{cfg.epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_mae={val_metrics['mae']:.4f} | "
                f"val_spearman={_fmt_metric(val_metrics.get('spearman'))} | "
                f"val_ndcg@5={_fmt_metric(val_metrics.get('ndcg@5'))} | "
                f"val_topk_recall@5={_fmt_metric(val_metrics.get('topk_recall@5'))} | "
                f"val_identity_suppression={_fmt_metric(val_metrics.get('identity_suppression'))} | "
                f"val_hard_slot_recall={_fmt_metric(val_metrics.get('hard_slot_recall'))}"
                + (f" | pearson_r={val_metrics.get('pearson_r', 0):.4f}"
                   if "pearson_r" in val_metrics else "")
            )

            # Scheduler step
            self._step_scheduler(epoch, val_loss)

            # Checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self._no_improve_count = 0
                if cfg.save_best_only:
                    checkpoint_name = getattr(cfg, "checkpoint_name", "best_model.pt")
                    self.save_checkpoint(
                        Path(cfg.checkpoint_dir) / checkpoint_name,
                        {"epoch": epoch, "val_loss": val_loss, **val_metrics},
                    )
            else:
                self._no_improve_count += 1

            # Early stopping
            if self._no_improve_count >= cfg.early_stop_patience:
                print(f"Early stopping at epoch {epoch} (best: {self.best_epoch})")
                break

        return self.history

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        """Evaluate on a dataloader. Returns dict of metrics."""
        self.model.eval()
        total_mse = 0.0
        total_mae = 0.0
        count = 0
        all_scores: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []
        all_masks: list[torch.Tensor] = []
        ranking_metric_values: dict[str, list[float]] = {
            "spearman": [],
            "ndcg@5": [],
            "topk_recall@5": [],
            "identity_suppression": [],
            "hard_slot_recall": [],
        }

        for batch in loader:
            # Pass labels=None to skip internal loss computation in forward_batch
            result = self.model.forward_batch(
                tasks=batch["tasks"],
                units_batch=batch["ius_batch"],
                labels=None,
            )
            mask = result["iu_mask"]
            scores = result["scores"]
            gt = batch["labels"].to(self.device)

            # Compute masked metrics once
            se = ((scores - gt) ** 2) * mask.float()
            total_mse += se.sum().item()
            ae = (scores - gt).abs() * mask.float()
            total_mae += ae.sum().item()
            count += mask.float().sum().item()

            all_scores.append(scores.cpu())
            all_labels.append(gt.cpu())
            all_masks.append(mask.cpu())

            for idx, units in enumerate(batch["ius_batch"]):
                n = len(units)
                true_vals = gt[idx, :n].detach().cpu().tolist()
                pred_vals = scores[idx, :n].detach().cpu().tolist()
                ranking_metric_values["spearman"].append(spearman_corr(true_vals, pred_vals))
                ranking_metric_values["ndcg@5"].append(ndcg_at_k(true_vals, pred_vals, k=5))
                ranking_metric_values["topk_recall@5"].append(topk_recall(true_vals, pred_vals, k=5, threshold=0.7))
                identity = identity_suppression_accuracy(units, pred_vals, threshold=0.1)
                hard = hard_slot_recall(units, pred_vals, threshold=0.6)
                if identity is not None:
                    ranking_metric_values["identity_suppression"].append(identity)
                if hard > 0:
                    ranking_metric_values["hard_slot_recall"].append(hard)

        if count == 0:
            return {"mse": float("inf"), "mae": float("inf")}

        metrics = {"mse": total_mse / count, "mae": total_mae / count}
        for key, values in ranking_metric_values.items():
            metrics[key] = sum(values) / len(values) if values else None

        # Advanced metrics on concatenated valid positions
        try:
            adv = compute_metrics(
                torch.cat(all_scores, dim=0),
                torch.cat(all_labels, dim=0),
                torch.cat(all_masks, dim=0),
            )
            metrics.update(adv)
        except Exception:
            pass

        self.model.train()
        return metrics

    def save_checkpoint(self, path: str | Path, extra: dict | None = None) -> None:
        """Save model, optimizer, and full config for exact restoration."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint: dict[str, Any] = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_config": self.config,
        }
        if self.model_cfg is not None:
            checkpoint["model_config"] = self.model_cfg
        if extra:
            checkpoint["metrics"] = extra
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore model and optimizer state."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        use_amp = getattr(self.config, "mixed_precision", False) and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        accum_steps = max(1, getattr(self.config, "grad_accumulation_steps", 1))
        for batch_idx, batch in enumerate(loader):
            with torch.autocast("cuda") if use_amp else _null_context():
                result = self.model.forward_batch(
                    tasks=batch["tasks"],
                    units_batch=batch["ius_batch"],
                    labels=batch["labels"].to(self.device),
                )
            loss = result["loss"]
            if loss is None:
                continue
            loss = loss / accum_steps  # normalize for gradient accumulation

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (batch_idx + 1) % accum_steps == 0:
                if scaler:
                    if self.config.grad_clip_norm > 0:
                        scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    if self.config.grad_clip_norm > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    self.optimizer.step()
                self.optimizer.zero_grad()

            batch_size = len(batch["tasks"])
            total_loss += loss.item() * accum_steps * batch_size
            total_samples += batch_size

            if batch_idx > 0 and batch_idx % self.config.log_interval == 0:
                print(f"  Epoch {epoch} batch {batch_idx}: loss={loss.item():.4f}")

        return total_loss / max(total_samples, 1)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        cfg = self.config
        backbone_params, proj_params, head_params = [], [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" in name or "transformer" in name:
                backbone_params.append(param)
            elif "proj" in name or "pos_encoding" in name:
                proj_params.append(param)
            else:
                head_params.append(param)
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": cfg.lr_backbone})
        if proj_params:
            groups.append({"params": proj_params, "lr": cfg.lr_projection})
        if head_params:
            groups.append({"params": head_params, "lr": cfg.lr_head})
        return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)

    def _build_scheduler(self):
        cfg = self.config

        # Warmup: linear increase from warmup_start_lr → base LR over warmup_epochs
        warmup_epochs = getattr(cfg, "warmup_epochs", 3)
        warmup_start = getattr(cfg, "warmup_start_lr", 1e-6)

        def _warmup_fn(epoch: int) -> float:
            if epoch < warmup_epochs:
                return warmup_start + (1.0 - warmup_start) * (epoch / warmup_epochs)
            return 1.0  # no scaling after warmup

        warmup = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=_warmup_fn)

        if cfg.scheduler_type == "plateau":
            main = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=cfg.scheduler_factor,
                patience=cfg.scheduler_patience,
                min_lr=cfg.min_lr,
            )
            self._main_is_plateau = True
        elif cfg.scheduler_type == "cosine":
            # Cosine over remaining epochs after warmup
            remaining = max(1, cfg.epochs - warmup_epochs)
            main = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=remaining, eta_min=cfg.min_lr,
            )
            self._main_is_plateau = False
        else:
            self._warmup = warmup
            return  # warmup only

        self._warmup = warmup
        self._main = main

    def _step_scheduler(self, epoch: int, val_loss: float) -> None:
        """Step schedulers: warmup first, then main after warmup_epochs."""
        if hasattr(self, "_main"):
            if epoch < getattr(self.config, "warmup_epochs", 3):
                self._warmup.step()
            elif hasattr(self, "_main_is_plateau") and self._main_is_plateau:
                self._main.step(val_loss)
            else:
                self._main.step()
        else:
            self._warmup.step()

    def _resolve_device(self, device: str) -> torch.device:
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        return torch.device(device)
