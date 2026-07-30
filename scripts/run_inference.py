#!/usr/bin/env python3
"""Backward-compatible launcher for the packaged dependency inference stage."""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.pipeline.dependency_inference import main, run_dependency_inference

__all__ = ["main", "run_dependency_inference"]


if __name__ == "__main__":
    raise SystemExit(main())
