"""Shared pytest bootstrap for importing the repository's source packages."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Collection and the default test run are offline by contract.  Libraries
# that support offline modes must never attempt an implicit model download.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("WANDB_DISABLED", "true")


@pytest.fixture(autouse=True)
def _block_outbound_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make an accidental network call fail immediately in the default suite."""

    if os.environ.get("MSI_ALLOW_NETWORK") == "1":
        return

    def blocked(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError(
            "Outbound network access is disabled during tests; "
            "set MSI_ALLOW_NETWORK=1 only for an explicit integration run."
        )

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
