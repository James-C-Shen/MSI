"""Local HuggingFace chat model client used by the TE-MSI pipeline."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from collections.abc import Mapping
from typing import Any


def cloud_thinking_extra_body(mode: str = "auto") -> dict[str, Any] | None:
    """Build the OpenAI-compatible thinking extension for supported providers."""
    normalized = str(mode).strip().lower()
    if normalized == "auto":
        return None
    if normalized not in {"enabled", "disabled"}:
        raise ValueError("cloud thinking mode must be one of: auto, enabled, disabled")
    return {"thinking": {"type": normalized}}


class HFChatModelClient:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        torch_dtype: str = "bf16",
        device_map: str = "auto",
        trust_remote_code: bool = True,
        max_new_tokens: int = 512,
        load_in_4bit: bool = False,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.device_map = device_map
        self.trust_remote_code = trust_remote_code
        self.max_new_tokens = max_new_tokens
        self.load_in_4bit = bool(load_in_4bit)
        self.model = None
        self.tokenizer = None
        self.model_load_count = 0
        self.generate_count = 0

    def preload(self) -> None:
        """Load the local model before a long-running search begins."""
        self._load()

    def _resolve_dtype(self) -> Any:
        import torch

        normalized = str(self.torch_dtype).lower()
        if normalized in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if normalized in {"fp16", "float16"}:
            return torch.float16
        if normalized in {"fp32", "float32"}:
            return torch.float32
        if normalized == "auto":
            return "auto"
        return torch.float32

    def _load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=self.trust_remote_code)
        kwargs = {
            "trust_remote_code": self.trust_remote_code,
        }
        dtype_value = self._resolve_dtype()
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            import torch

            compute_dtype = torch.bfloat16 if dtype_value == "auto" else dtype_value
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        if self.device_map:
            kwargs["device_map"] = self.device_map
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=dtype_value, **kwargs)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, torch_dtype=dtype_value, **kwargs)
        if not self.device_map and self.device.startswith("cuda"):
            self.model = self.model.cuda()
        self._sanitize_model_generation_config()
        self.model.eval()
        self.model_load_count += 1

    def _sanitize_model_generation_config(self) -> None:
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is None:
            return
        for name in ("max_length", "temperature", "top_p", "top_k"):
            if hasattr(generation_config, name):
                setattr(generation_config, name, None)

    def _get_model_input_device(self):
        import torch

        if self.model is not None:
            try:
                embeddings = self.model.get_input_embeddings()
                if embeddings is not None and getattr(embeddings, "weight", None) is not None:
                    return embeddings.weight.device
            except Exception:
                pass
            try:
                return next(self.model.parameters()).device
            except Exception:
                pass
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _tokenize_messages(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        assert self.tokenizer is not None
        if getattr(self.tokenizer, "chat_template", None):
            try:
                input_ids = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                if isinstance(input_ids, Mapping) or hasattr(input_ids, "items"):
                    return dict(input_ids)
                return {"input_ids": input_ids}
            except TypeError:
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                return dict(self.tokenizer(text, return_tensors="pt"))
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else None
        user = messages[-1]["content"] if messages else ""
        prefix = f"{system}\n\n" if system else ""
        return dict(self.tokenizer(f"{prefix}{user}", return_tensors="pt"))

    def _build_generation_kwargs(self) -> dict[str, Any]:
        assert self.tokenizer is not None
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
        }
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if eos_token_id is not None:
            gen_kwargs["eos_token_id"] = eos_token_id
        if pad_token_id is not None:
            gen_kwargs["pad_token_id"] = pad_token_id
        elif eos_token_id is not None:
            gen_kwargs["pad_token_id"] = eos_token_id
        return gen_kwargs

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        import torch

        self._load()
        assert self.model is not None
        assert self.tokenizer is not None
        self._sanitize_model_generation_config()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        inputs = self._tokenize_messages(messages)
        input_device = self._get_model_input_device()
        inputs = {key: value.to(input_device) if hasattr(value, "to") else value for key, value in inputs.items()}
        gen_kwargs = self._build_generation_kwargs()
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        self.generate_count += 1
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class OpenAIChatModelClient:
    """OpenAI-compatible cloud chat client for API-backed experiments."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4.1-nano",
        base_url: str | None = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        timeout: float = 180.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 2.0,
        client: Any | None = None,
        cache: Any | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("An API key is required for the OpenAI cloud client")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("Install the openai package for API-backed cloud inference") from exc
            kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs)
        self.client = client
        self.cache = cache
        self.model = model
        self.base_url = base_url
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.extra_body = dict(extra_body) if extra_body else None
        self.model_load_count = 0
        self.generate_count = 0
        self.api_calls = 0
        self.failures = 0
        self.retry_count = 0
        self.empty_completions = 0

    def _capture_raw_response(
        self,
        *,
        raw_response: Any,
        prompt: str,
        attempt: int,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        """Optionally persist a provider response body for outage diagnosis.

        This is deliberately opt-in: set ``MSI_RAW_CLOUD_RESPONSE_LOG`` to a
        JSONL path.  The record contains the full provider response body and
        non-sensitive request metadata, but never the API key or prompt text.
        Keeping the prompt out of the log makes it suitable for diagnosing an
        empty completion without creating an additional PII copy.
        """
        output_path = os.getenv("MSI_RAW_CLOUD_RESPONSE_LOG", "").strip()
        if not output_path:
            return
        try:
            if hasattr(raw_response, "model_dump"):
                payload = raw_response.model_dump(mode="json")
            elif isinstance(raw_response, Mapping):
                payload = dict(raw_response)
            else:
                payload = {"repr": repr(raw_response)}
            record = {
                "captured_at_unix": time.time(),
                "model": self.model,
                "base_url": self.base_url,
                "attempt": attempt + 1,
                "request_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "request_prompt_characters": len(prompt),
                "http_status": status_code,
                "request_id": request_id,
                "response": payload,
            }
            with open(output_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            # Diagnostics must never change the inference outcome.
            return

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        """Retry transient transport/provider failures, not malformed requests."""
        name = exc.__class__.__name__
        if name in {
            "APITimeoutError",
            "APIConnectionError",
            "RateLimitError",
            "InternalServerError",
            "ServiceUnavailableError",
        }:
            return True
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        status_code = getattr(exc, "status_code", None)
        return status_code in {408, 429} or isinstance(status_code, int) and status_code >= 500

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        cache_key = hashlib.sha256(
            json.dumps(
                {
                    "model": self.model,
                    "base_url": self.base_url,
                    "messages": messages,
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "extra_body": self.extra_body,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None and isinstance(cached.get("response"), str):
                return cached["response"]
        for attempt in range(self.max_retries + 1):
            try:
                self.api_calls += 1
                create_kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
                if self.extra_body is not None:
                    create_kwargs["extra_body"] = self.extra_body
                raw_log_enabled = bool(os.getenv("MSI_RAW_CLOUD_RESPONSE_LOG", "").strip())
                if raw_log_enabled and hasattr(self.client.chat.completions, "with_raw_response"):
                    raw_http_response = self.client.chat.completions.with_raw_response.create(**create_kwargs)
                    response = raw_http_response.parse()
                    self._capture_raw_response(
                        raw_response=response,
                        prompt=prompt,
                        attempt=attempt,
                        status_code=getattr(raw_http_response, "status_code", None),
                        request_id=getattr(raw_http_response, "request_id", None),
                    )
                else:
                    response = self.client.chat.completions.create(**create_kwargs)
                    if raw_log_enabled:
                        self._capture_raw_response(
                            raw_response=response,
                            prompt=prompt,
                            attempt=attempt,
                            request_id=getattr(response, "_request_id", None),
                        )
                self.generate_count += 1
                content = str(response.choices[0].message.content or "").strip()
                if not content:
                    # A blank completion cannot serve as either a task answer
                    # or an open-task reference anchor.  In particular, never
                    # persist it in the response cache: doing so silently
                    # contaminates every later method that shares the cache.
                    self.empty_completions += 1
                    if attempt < self.max_retries:
                        self.retry_count += 1
                        delay = self.retry_backoff_seconds * (2**attempt)
                        if delay:
                            time.sleep(delay)
                        continue
                    raise RuntimeError(
                        f"Cloud model returned an empty completion after {self.max_retries + 1} attempts"
                    )
                if self.cache is not None:
                    self.cache.put(cache_key, {"model": self.model, "response": content})
                return content
            except Exception as exc:
                if attempt >= self.max_retries or not self._is_retryable(exc):
                    self.failures += 1
                    raise
                self.retry_count += 1
                delay = self.retry_backoff_seconds * (2**attempt)
                if delay:
                    time.sleep(delay)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "backend": "openai_chat_completions",
            "model": self.model,
            "base_url": self.base_url,
            "api_calls": self.api_calls,
            "failures": self.failures,
            "retries": self.retry_count,
            "empty_completions": self.empty_completions,
            "cache": self.cache.diagnostics() if self.cache is not None else None,
        }

    def unload(self) -> None:
        return None
