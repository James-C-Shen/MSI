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
from te_msi.pipeline.model_client import OpenAIChatModelClient, cloud_thinking_extra_body  # noqa: E402


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("OPENAI_CLOUD_MODEL", ""))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument(
        "--cloud-thinking-mode",
        choices=["auto", "enabled", "disabled"],
        default=os.getenv("MSI_CLOUD_THINKING_MODE", os.getenv("DEEPSEEK_THINKING_MODE", "auto")),
        help="OpenAI-compatible thinking extension; use disabled for DeepSeek V4 non-thinking mode.",
    )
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
        extra_body=cloud_thinking_extra_body(args.cloud_thinking_mode),
    )
    response = client.generate("Reply exactly with: OK")
    print(json.dumps({
        "status": "ok",
        "model": args.model,
        "base_url": os.getenv(args.base_url_env) or None,
        "cloud_thinking_mode": args.cloud_thinking_mode,
        "response_nonempty": bool(response.strip()),
        "response_length": len(response),
        "diagnostics": client.diagnostics(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
