#!/usr/bin/env python3
"""Backward-compatible launcher for the official TE-MSI inference CLI."""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
