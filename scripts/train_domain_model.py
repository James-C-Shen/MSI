#!/usr/bin/env python3
"""Unified domain training entrypoint for TE-MSI dependency models."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def run_pipeline(
    domain: str,
    num_samples: int = 3000,
    seed: int = 42,
    shapley_samples: int = 64,
    device: str = "cpu",
    backbone_path: str | None = None,
    skip_generate: bool = False,
    skip_label: bool = False,
    skip_train: bool = False,
) -> None:
    """Run prompt generation, label generation, and model training for one domain."""
    if domain not in {"travel", "medical"}:
        raise ValueError("domain must be 'travel' or 'medical'")

    python = sys.executable
    prompt_path = (Path("data") / f"{domain}_prompts.jsonl").as_posix()
    label_path = (Path("data") / f"shapley_train_{domain}.jsonl").as_posix()
    checkpoint_dir = (Path("checkpoints") / domain).as_posix()

    if not skip_generate:
        if domain == "medical":
            _run(
                [
                    python,
                    "scripts/generate_medical_prompts.py",
                    "--output",
                    prompt_path,
                    "--num-samples",
                    str(num_samples),
                    "--seed",
                    str(seed),
                ]
            )
        else:
            generator = Path("scripts/generate_travel_prompts.py")
            if generator.exists():
                _run(
                    [
                        python,
                        str(generator),
                        "--output",
                        prompt_path,
                        "--num-samples",
                        str(num_samples),
                        "--seed",
                        str(seed),
                    ]
                )
            else:
                print(
                    "scripts/generate_travel_prompts.py not found; "
                    f"using existing {prompt_path}.",
                    flush=True,
                )

    if not skip_label:
        task_type = "medical_diagnosis" if domain == "medical" else "travel_planning"
        instruction = "What is the likely diagnosis?" if domain == "medical" else "help plan"
        _run(
            [
                python,
                "scripts/shapley_label.py",
                "--input",
                prompt_path,
                "--output",
                label_path,
                "--task-type",
                task_type,
                "--instruction",
                instruction,
                "--label-mode",
                "schema_shapley_calibrated",
                "--shapley-samples",
                str(shapley_samples),
                "--disable-llm-judge",
                "--seed",
                str(seed),
            ]
        )

    if not skip_train:
        command = [
            python,
            "scripts/train_dependency.py",
            "--train",
            label_path,
            "--config",
            "configs/train.yaml",
            "--model-config",
            "configs/model.yaml",
            "--domain",
            domain,
            "--output-dir",
            checkpoint_dir,
            "--checkpoint-name",
            "best_model.pt",
            "--device",
            device,
        ]
        if backbone_path:
            print(
                "Note: --backbone-path is accepted for command compatibility; "
                "set configs/model.yaml backbone.name to use it during training.",
                flush=True,
            )
        _run(command)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a domain-specific TE-MSI dependency model")
    parser.add_argument("--domain", choices=["travel", "medical"], required=True)
    parser.add_argument("--num-samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shapley-samples", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backbone-path", default=None)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--skip-label", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    run_pipeline(
        domain=args.domain,
        num_samples=args.num_samples,
        seed=args.seed,
        shapley_samples=args.shapley_samples,
        device=args.device,
        backbone_path=args.backbone_path,
        skip_generate=args.skip_generate,
        skip_label=args.skip_label,
        skip_train=args.skip_train,
    )


if __name__ == "__main__":
    main()
