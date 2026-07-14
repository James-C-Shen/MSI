"""Reproducible, secret-free experiment environment records."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
from typing import Any


PACKAGES = ("torch", "transformers", "tokenizers", "gliner", "numpy")


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_experiment_environment(
    *,
    model_path: str | None = None,
    tokenizer_path: str | None = None,
    model_repository_id: str | None = None,
    model_revision: str | None = None,
    device: str = "cpu",
    dtype: str | None = None,
    global_threshold: float | None = None,
    per_label_thresholds: dict[str, float] | None = None,
    merger_config: dict[str, Any] | None = None,
    request_builder_config: dict[str, Any] | None = None,
    tokenizer_warning: str | None = None,
) -> dict[str, Any]:
    packages = {name: _version(name) for name in PACKAGES}
    cuda_available = False
    cuda_version = None
    gpu_name = None
    tokenizer_class = None
    tokenizer_smoke: dict[str, Any] | None = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_version = torch.version.cuda
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer

        tokenizer_source = tokenizer_path or model_path
        if tokenizer_source:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=True)
            tokenizer_class = type(tokenizer).__name__
            tokenizer_smoke = tokenizer_offset_smoke_test(tokenizer)
    except Exception:
        tokenizer_class = None
    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip() or None
    git_dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False).stdout.strip())
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "conda_env_name": os.environ.get("CONDA_DEFAULT_ENV"),
        "packages": packages,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "model_path": model_path,
        "tokenizer_path": tokenizer_path,
        "model_repository_id": model_repository_id,
        "model_revision": model_revision,
        "tokenizer_class": tokenizer_class,
        "device": device,
        "dtype": dtype,
        "global_threshold": global_threshold,
        "per_label_thresholds": dict(per_label_thresholds or {}),
        "merger_config": dict(merger_config or {}),
        "request_builder_config": dict(request_builder_config or {}),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "tokenizer_compatibility_warning": tokenizer_warning,
        "tokenizer_offset_smoke_test": tokenizer_smoke,
    }


def tokenizer_offset_smoke_test(tokenizer: Any, text: str = "A 45-year-old takes aspirin.") -> dict[str, Any]:
    try:
        encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        offsets = encoded.get("offset_mapping", [])
        valid = bool(offsets) and all(0 <= int(start) <= int(end) <= len(text) for start, end in offsets)
        reconstructed = "".join(text[int(start):int(end)] for start, end in offsets if int(end) > int(start))
        return {"valid": valid, "offset_count": len(offsets), "non_whitespace_preserved": "".join(reconstructed.split()) == "".join(text.split())}
    except Exception as exc:
        return {"valid": False, "error": type(exc).__name__}


def write_environment_record(record: dict[str, Any], output: str | Path, freeze_output: str | Path | None = None) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if freeze_output is not None:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False)
        freeze_path = Path(freeze_output)
        freeze_path.parent.mkdir(parents=True, exist_ok=True)
        freeze_path.write_text(freeze.stdout, encoding="utf-8")
