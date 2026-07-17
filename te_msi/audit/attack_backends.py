"""Generation backends for black-box recovery attacks."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol


class AttackBackend(Protocol):
    model_name: str

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_tokens: int, seed: int | None = None) -> str: ...


class FakeAttackBackend:
    def __init__(self, responses: list[str] | Callable[[str, str], str], model_name: str = "fake-attacker") -> None:
        self.responses = responses
        self.model_name = model_name
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_tokens: int, seed: int | None = None) -> str:
        del temperature, max_tokens, seed
        index = self.calls
        self.calls += 1
        if callable(self.responses):
            return str(self.responses(system_prompt, user_prompt))
        if index >= len(self.responses):
            raise IndexError("fake backend has no remaining response")
        return str(self.responses[index])


class OpenAICompatibleAttackBackend:
    def __init__(self, model_name: str, *, api_key: str, base_url: str | None = None, timeout: float = 180.0, max_retries: int = 2, client: Any | None = None) -> None:
        if not api_key:
            raise ValueError("attack backend API key is required")
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self.client = client
        self.model_name = model_name
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_tokens: int, seed: int | None = None) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                kwargs: dict[str, Any] = {"model": self.model_name, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], "temperature": temperature, "max_tokens": max_tokens}
                if seed is not None:
                    kwargs["seed"] = seed
                response = self.client.chat.completions.create(**kwargs)
                return str(response.choices[0].message.content or "").strip()
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(30.0, 2.0 ** attempt))
        assert last_error is not None
        raise last_error


class HFAttackBackend:
    def __init__(self, model_name: str, *, device: str = "cuda", dtype: str = "bf16", trust_remote_code: bool = True) -> None:
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self.model = None
        self.tokenizer = None

    def preload(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, "auto": "auto"}.get(self.dtype, torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=self.trust_remote_code)
        device_map: Any = "auto" if self.device == "auto" else {"": self.device}
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype, trust_remote_code=self.trust_remote_code, device_map=device_map)
        self.model.eval()

    def generate(self, system_prompt: str, user_prompt: str, *, temperature: float, max_tokens: int, seed: int | None = None) -> str:
        self.preload()
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        generation = {"max_new_tokens": max_tokens, "do_sample": temperature > 0, "pad_token_id": self.tokenizer.eos_token_id}
        if temperature > 0:
            generation["temperature"] = temperature
        with torch.inference_mode():
            output = self.model.generate(**inputs, **generation)
        generated = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except Exception:
            pass
