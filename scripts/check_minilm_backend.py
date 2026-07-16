#!/usr/bin/env python3
"""Diagnostic script for the MiniLM embedding backend.

Usage::

    python scripts/check_minilm_backend.py \\
        --model-path /home/shenchenxi/models/all-MiniLM-L6-v2 \\
        --device cpu \\
        --backend transformers \\
        --strict \\
        --json-out outputs/minilm_backend_diagnostic.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

# Ensure project root on path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.exposure.semantic_preservation import MiniLMSimilarityBackend  # noqa: E402

DEFAULT_TEXTS = [
    "65-year-old",
    "older adult",
    "cough",
    "a respiratory symptom",
    "fever",
    "a constitutional symptom",
]

TEST_PAIRS = [
    ("65-year-old", "older adult"),
    ("cough", "a respiratory symptom"),
    ("fever", "a constitutional symptom"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="MiniLM backend diagnostic")
    parser.add_argument(
        "--model-path",
        default=os.getenv("MSI_EMBEDDING_MODEL_PATH", ""),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--backend",
        choices=["auto", "sentence_transformers", "transformers"],
        default="auto",
    )
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    print("MiniLM Backend Diagnostic")
    print("-" * 50)

    # Versions
    print(f"Python version: {sys.version.split()[0]}")
    try:
        import transformers
        print(f"transformers version: {transformers.__version__}")
    except ImportError:
        print("transformers: NOT INSTALLED")

    try:
        import sentence_transformers
        print(f"sentence-transformers version: {sentence_transformers.__version__}")
    except ImportError:
        print("sentence-transformers: NOT INSTALLED")

    # Model path
    model_path = Path(args.model_path)
    print(f"model_path: {args.model_path}")
    print(f"model_path_exists: {model_path.exists()}")

    if not model_path.exists():
        print(f"ERROR: model path does not exist: {args.model_path}")
        return 1

    # Check key files
    for fname in ["config.json", "tokenizer_config.json", "pytorch_model.bin", "model.safetensors"]:
        exists = (model_path / fname).exists()
        print(f"  {fname}: {'present' if exists else 'missing'}")

    pooling_config = model_path / "1_Pooling" / "config.json"
    pooling_keys: list[str] = []
    if pooling_config.exists():
        try:
            pc = json.loads(pooling_config.read_text())
            pooling_keys = sorted(pc.keys())
            print(f"  Pooling config keys: {pooling_keys}")
        except Exception as exc:
            print(f"  Pooling config: ERROR reading: {exc}")
    else:
        print("  1_Pooling/config.json: missing")

    # Pooling signature
    try:
        from sentence_transformers.models import Pooling
        sig = inspect.signature(Pooling.__init__)
        print(f"  Pooling.__init__ signature: {sig}")
    except Exception as exc:
        print(f"  Pooling.__init__: could not inspect: {exc}")

    print()
    print(f"requested_backend: {args.backend}")

    # Load backend
    backend = MiniLMSimilarityBackend(
        model_path=args.model_path,
        device=args.device,
        backend_mode=args.backend,
    )

    # First pass: compute similarities
    print("\n--- First pass ---")
    similarities: dict[tuple[str, str], float] = {}
    for a, b in TEST_PAIRS:
        sim = backend.similarity(a, b)
        similarities[(a, b)] = sim
        print(f"  {a} <-> {b}: {sim:.4f}")

    # Second pass: verify cache
    print("\n--- Cache check (second pass) ---")
    cache_ok = True
    for a, b in TEST_PAIRS:
        sim2 = backend.similarity(a, b)
        if abs(sim2 - similarities[(a, b)]) > 1e-6:
            print(f"  FAIL: {a} <-> {b}: {sim2:.4f} != {similarities[(a,b)]:.4f}")
            cache_ok = False
        else:
            print(f"  {a} <-> {b}: {sim2:.4f} (cached, OK)")
    print(f"\nCACHE CHECK: {'PASS' if cache_ok else 'FAIL'}")

    # Diagnostics
    diag = backend.diagnostics()
    print("\n--- Diagnostics ---")
    for key, value in diag.items():
        print(f"  {key}: {value}")

    real_ok = bool(
        diag.get("using_real_embeddings")
        and diag.get("active_backend") in {"sentence_transformers", "transformers_mean_pooling"}
        and diag.get("model_load_count", 0) >= 1
        and diag.get("encode_count", 0) >= 1
        and diag.get("encoded_text_count", 0) >= 1
        and diag.get("embedding_cache_size", 0) >= 1
        and diag.get("similarity_cache_size", 0) >= 1
    )
    print(f"\nREAL EMBEDDING CHECK: {'PASS' if real_ok else 'FAIL'}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(
            {
                "model_path": args.model_path,
                "requested_backend": args.backend,
                "similarities": {f"{a} <-> {b}": sim for (a, b), sim in similarities.items()},
                "diagnostics": diag,
                "real_embedding_check": real_ok,
                "cache_check": cache_ok,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n")
        print(f"\nDiagnostic saved to {out_path}")

    if args.strict and not real_ok:
        print("\nFAIL: strict mode requires real embeddings to succeed.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
