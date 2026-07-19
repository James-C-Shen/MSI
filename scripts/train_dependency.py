#!/usr/bin/env python3
"""Training CLI for the TE-MSI Task Dependency model.

Usage::

    python scripts/train_dependency.py \\
        --train data/train.jsonl \\
        --model-config configs/model.yaml \\
        --train-config configs/train.yaml

Outputs checkpoint files into the directory specified by
``train_config.checkpoint_dir``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

# Ensure the project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.data.dataset import DependencyDataset  # noqa: E402
from te_msi.data.split import split_records  # noqa: E402
from te_msi.models.dependency_model import DependencyModel  # noqa: E402
from te_msi.training.config import ModelConfig, TrainConfig  # noqa: E402
from te_msi.training.trainer import Trainer  # noqa: E402


def load_model_config(path: str) -> ModelConfig:
    """Load ModelConfig from a YAML file."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    m = raw["model"]
    backbone = m["backbone"]
    proj = m["projection"]
    ca = m["cross_attention"]
    mlp = m["mlp_head"]
    pe = m.get("position_encoding", {})
    loss = m.get("loss", {})
    return ModelConfig(
        backbone_name=backbone["name"],
        freeze_backbone=backbone.get("freeze", True),
        max_seq_length=backbone.get("max_seq_length", 512),
        d_model=proj["d_model"],
        n_heads=ca["n_heads"],
        attn_dropout=ca.get("dropout", 0.1),
        mlp_hidden_dim=mlp["hidden_dim"],
        mlp_dropout=mlp.get("dropout", 0.1),
        mlp_activation=mlp.get("activation", "relu"),
        pos_encoding_type=pe.get("type", "sinusoidal"),
        max_positions=pe.get("max_positions", 64),
        loss_type=loss.get("type", "mse"),
        huber_delta=loss.get("huber_delta", 0.1),
    )


def load_train_config(path: str) -> TrainConfig:
    """Load TrainConfig from a YAML file."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    t = raw["training"]
    opt = t["optimizer"]
    warm = t.get("warmup", {})
    sched = t.get("scheduler", {})
    loop = t["loop"]
    hw = t.get("hardware", {})
    log = t.get("logging", {})
    return TrainConfig(
        lr_backbone=opt["lr"].get("backbone", 1e-5),
        lr_projection=opt["lr"].get("projection", 5e-5),
        lr_head=opt["lr"].get("mlp_head", 1e-4),
        weight_decay=opt.get("weight_decay", 0.01),
        warmup_epochs=warm.get("epochs", 3),
        warmup_start_lr=warm.get("start_lr", 1e-6),
        scheduler_type=sched.get("type", "plateau"),
        scheduler_factor=sched.get("factor", 0.5),
        scheduler_patience=sched.get("patience", 3),
        min_lr=sched.get("min_lr", 1e-7),
        epochs=loop.get("epochs", 50),
        batch_size=loop.get("batch_size", 16),
        grad_clip_norm=loop.get("grad_clip_norm", 1.0),
        early_stop_patience=loop.get("early_stop_patience", 10),
        val_split=raw["training"].get("data", {}).get("val_split", 0.2),
        num_workers=hw.get("num_workers", 0),
        seed=hw.get("seed", 42),
        log_interval=log.get("log_interval", 10),
        checkpoint_dir=log.get("checkpoint_dir", "checkpoints"),
        save_best_only=log.get("save_best_only", True),
        device=hw.get("device", "auto"),
        mixed_precision=hw.get("mixed_precision", False),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TE-MSI Dependency Model")
    parser.add_argument("--train", required=True, help="Path to training JSONL")
    parser.add_argument("--val", default=None, help="Path to validation JSONL")
    parser.add_argument(
        "--model-config", default="configs/model.yaml", help="Model YAML config"
    )
    parser.add_argument(
        "--train-config", "--config", default="configs/train.yaml", help="Training YAML config"
    )
    parser.add_argument("--output-dir", default=None, help="Override checkpoint output directory")
    parser.add_argument("--checkpoint-name", default="best_model.pt", help="Best checkpoint filename")
    parser.add_argument("--domain", choices=["travel", "medical", "legal", "open_dialogue", "generic"], default="generic")
    parser.add_argument(
        "--device", default=None, help="Override device (cpu, cuda, cuda:0)"
    )
    parser.add_argument(
        "--split-mode",
        choices=["random", "template"],
        default="random",
        help="Validation split mode when --val is omitted",
    )
    args = parser.parse_args()

    # Configs
    model_cfg = load_model_config(args.model_config)
    train_cfg = load_train_config(args.train_config)
    if args.device:
        train_cfg.device = args.device
    if args.output_dir:
        train_cfg.checkpoint_dir = args.output_dir
    train_cfg.checkpoint_name = args.checkpoint_name

    print(f"Model config: {json.dumps(model_cfg.__dict__, indent=2, default=str)}")
    print(f"Train config: {json.dumps(train_cfg.__dict__, indent=2, default=str)}")
    print(f"Training domain: {args.domain}")
    print(f"Saving checkpoint to: {Path(train_cfg.checkpoint_dir) / train_cfg.checkpoint_name}")

    # Data
    print(f"Loading data from {args.train} ...")
    val_dataset = None
    if args.val:
        train_dataset = DependencyDataset.from_jsonl(args.train)
        print(f"  {len(train_dataset)} training records")
        val_dataset = DependencyDataset.from_jsonl(args.val)
        print(f"  {len(val_dataset)} validation records")
    elif args.split_mode == "template":
        with open(args.train, "r", encoding="utf-8") as fh:
            raw_records = [json.loads(line) for line in fh if line.strip()]
        train_records, val_records = split_records(
            raw_records,
            val_split=train_cfg.val_split,
            split_mode="template",
            seed=train_cfg.seed,
        )
        train_dataset = DependencyDataset.from_dicts(train_records)
        val_dataset = DependencyDataset.from_dicts(val_records)
        print(f"  {len(train_dataset)} training records")
        print(f"  {len(val_dataset)} validation records")
    else:
        train_dataset = DependencyDataset.from_jsonl(args.train)
        print(f"  {len(train_dataset)} training records")

    # Model
    print("Building model (loading backbones + initializing layers) ...", flush=True)
    try:
        model = DependencyModel(model_cfg=model_cfg, freeze_backbone=model_cfg.freeze_backbone)
    except Exception as exc:
        print(f"ERROR building model: {exc}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    print("  Model built. Setting up trainer ...", flush=True)

    # Train
    trainer = Trainer(model, train_cfg, device=train_cfg.device, model_cfg=model_cfg)
    history = trainer.fit(train_dataset, val_dataset)

    # Save final history
    history_path = Path(train_cfg.checkpoint_dir) / "history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_payload = {
        "domain": args.domain,
        "checkpoint": str(Path(train_cfg.checkpoint_dir) / train_cfg.checkpoint_name),
        "best_val_loss": min(history.get("val_loss", [float("inf")])),
        "best_val_mae": min(history.get("val_mae", [float("inf")])),
        "epochs": list(range(1, len(history.get("train_loss", [])) + 1)),
        "history": history,
    }
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(history_payload, fh, indent=2)
    print(f"History saved to {history_path}")
    print("Done.")


if __name__ == "__main__":
    main()
