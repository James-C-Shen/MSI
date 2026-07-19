#!/usr/bin/env python
"""Safely probe an OpenAI-compatible cloud endpoint with a minimal request."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.config.env import load_project_env  # noqa: E402
from te_msi.pipeline.model_client import OpenAIChatModelClient  # noqa: E402


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("OPENAI_CLOUD_MODEL", ""))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()
    if not args.model:
        raise ValueError("Pass --model or set OPENAI_CLOUD_MODEL")
    key = os.getenv(args.api_key_env, "")
    if not key:
        raise ValueError(f"{args.api_key_env} is empty")
    client = OpenAIChatModelClient(
        api_key=key,
        model=args.model,
        base_url=os.getenv(args.base_url_env) or None,
        max_tokens=args.max_tokens,
        timeout=60,
    )
    response = client.generate("Reply exactly with: OK")
    print(json.dumps({
        "status": "ok",
        "model": args.model,
        "base_url": os.getenv(args.base_url_env) or None,
        "response_nonempty": bool(response.strip()),
        "response_length": len(response),
        "diagnostics": client.diagnostics(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
