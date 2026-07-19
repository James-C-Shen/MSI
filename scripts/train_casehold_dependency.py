#!/usr/bin/env python3
"""One-command, resumable CaseHOLD legal dependency training pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def main() -> int:
    parser = argparse.ArgumentParser(description="Label and train the CaseHOLD legal dependency model")
    parser.add_argument("--stage", choices=("labels", "train", "all"), default="all")
    parser.add_argument("--input", default="/home/shenchenxi/Operationalize-Data-Minimization/Prefiltered datasets/casehold.jsonl")
    parser.add_argument("--data-dir", default="data/dependency_legal_casehold_v1")
    parser.add_argument("--checkpoint-dir", default="checkpoints/legal")
    parser.add_argument("--teacher-model-path", default="/home/shenchenxi/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.stage in {"labels", "all"}:
        command = [
            PYTHON, "scripts/build_casehold_dependency_labels.py",
            "--input", args.input,
            "--output-dir", str(data_dir),
            "--model-path", args.teacher_model_path,
            "--device", args.device,
            "--dtype", args.dtype,
        ]
        if args.max_samples is not None:
            command.extend(["--max-samples", str(args.max_samples)])
        if args.resume:
            command.append("--resume")
        if args.load_in_4bit:
            command.append("--load-in-4bit")
        subprocess.run(command, cwd=ROOT, check=True)
    if args.stage in {"train", "all"}:
        command = [
            PYTHON, "scripts/train_dependency.py",
            "--train", str(data_dir / "train.jsonl"),
            "--val", str(data_dir / "validation.jsonl"),
            "--domain", "legal",
            "--model-config", args.model_config,
            "--train-config", args.train_config,
            "--output-dir", args.checkpoint_dir,
            "--checkpoint-name", "best_model.pt",
            "--device", args.device,
        ]
        subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
