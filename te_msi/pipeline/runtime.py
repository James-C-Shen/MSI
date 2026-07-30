"""Production model-client construction for the TE-MSI inference runtime."""

from __future__ import annotations

import os
from typing import Any

from te_msi.pipeline.model_client import (
    HFChatModelClient,
    OpenAIChatModelClient,
    cloud_thinking_extra_body,
)
from te_msi.utility.cache import JSONLCache


def build_cloud_client(
    *,
    backend: str,
    model_path: str | None,
    model: str,
    api_key_env: str,
    base_url: str | None,
    device: str,
    torch_dtype: str,
    max_new_tokens: int,
    max_tokens: int,
    temperature: float,
    timeout: float,
    max_retries: int,
    response_cache_path: str | None = None,
    thinking_mode: str = "auto",
    thinking_parameter: str = "thinking",
    enforce_model_identity: bool = False,
    load_in_4bit: bool = False,
) -> Any:
    """Build the single cloud-side client used by one TE-MSI request.

    ``hf`` keeps the cloud model local for fully offline deployments. The
    ``openai`` backend targets OpenAI-compatible gateways and is the default
    production boundary in the CLI. No network request is made here; the
    client only performs I/O when ``generate`` is called after boundary
    validation.
    """

    normalized = str(backend).strip().lower()
    if normalized == "hf":
        if not str(model_path or "").strip():
            raise ValueError("cloud_model_path is required when cloud_backend=hf")
        return HFChatModelClient(
            str(model_path),
            device=device,
            torch_dtype=torch_dtype,
            max_new_tokens=max_new_tokens,
            load_in_4bit=load_in_4bit,
        )
    if normalized != "openai":
        raise ValueError("cloud_backend must be one of: hf, openai")

    api_key = os.getenv(api_key_env, "").strip()
    if not api_key:
        raise ValueError(
            f"Missing API key in ${api_key_env}; set it for cloud_backend=openai"
        )
    cache = JSONLCache(response_cache_path) if response_cache_path else None
    return OpenAIChatModelClient(
        api_key=api_key,
        model=model,
        base_url=base_url or None,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        cache=cache,
        extra_body=cloud_thinking_extra_body(
            thinking_mode,
            parameter=thinking_parameter,
        ),
        enforce_model_identity=enforce_model_identity,
    )


def build_local_client(
    *,
    model_path: str,
    device: str,
    torch_dtype: str,
    max_new_tokens: int,
    load_in_4bit: bool = False,
) -> HFChatModelClient:
    """Build the trusted local refinement client."""

    if not str(model_path or "").strip():
        raise ValueError("local_model_path is required unless local refinement is disabled")
    return HFChatModelClient(
        model_path,
        device=device,
        torch_dtype=torch_dtype,
        max_new_tokens=max_new_tokens,
        load_in_4bit=load_in_4bit,
    )
