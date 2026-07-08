"""HuggingFace chat model client for local inference.

Wraps transformers AutoTokenizer / AutoModelForCausalLM with apply_chat_template
support. Models are loaded on demand and can be explicitly unloaded to free VRAM.
"""

from __future__ import annotations

import gc
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class HFChatModelClient:
    """Lightweight wrapper for HuggingFace causal LM chat models."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        torch_dtype: str = "bf16",
        device_map: str = "auto",
        trust_remote_code: bool = True,
        max_new_tokens: int = 512,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self._torch_dtype_str = torch_dtype
        self._device_map = device_map
        self._trust_remote_code = trust_remote_code
        self.max_new_tokens = max_new_tokens

        self._model: Any = None
        self._tokenizer: Any = None

        self._load()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_dtype(self) -> torch.dtype:
        dtype_map = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        return dtype_map.get(self._torch_dtype_str.lower(), torch.bfloat16)

    def _load(self) -> None:
        torch_dtype = self._resolve_dtype()

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=self._trust_remote_code,
        )

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch_dtype,
            device_map=self._device_map,
            trust_remote_code=self._trust_remote_code,
        )
        self._model.eval()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self, prompt: str, system_prompt: str | None = None
    ) -> str:
        """Generate a response for the given prompt.

        Prefers tokenizer.apply_chat_template when available; falls back to
        plain text generation otherwise.
        """
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Model not loaded – call _load() first.")

        # Build messages
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Try chat template first
        if hasattr(self._tokenizer, "apply_chat_template") and self._tokenizer.chat_template:
            inputs = self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        else:
            # Fallback: concatenate system + user into a plain prompt
            text = prompt
            if system_prompt:
                text = f"{system_prompt}\n\n{prompt}"
            inputs = self._tokenizer(text, return_tensors="pt")

        # Move to the model's device
        input_ids = inputs if isinstance(inputs, torch.Tensor) else inputs["input_ids"]
        if hasattr(self._model, "device"):
            input_ids = input_ids.to(self._model.device)
        elif self.device != "cpu" and torch.cuda.is_available():
            input_ids = input_ids.to(self.device)

        # Generate with do_sample=False to avoid temperature warning
        output_ids = self._model.generate(
            input_ids,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )

        # Decode only the newly generated tokens
        output_text = self._tokenizer.decode(
            output_ids[0][input_ids.shape[1] :], skip_special_tokens=True
        )
        return output_text.strip()

    def unload(self) -> None:
        """Release model and tokenizer to free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
