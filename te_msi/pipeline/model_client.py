"""Local HuggingFace chat model client used by the TE-MSI pipeline."""

from __future__ import annotations

import gc
import copy


class HFChatModelClient:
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
        self.torch_dtype = torch_dtype
        self.device_map = device_map
        self.trust_remote_code = trust_remote_code
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.tokenizer = None

    def _torch_dtype(self):
        import torch

        if self.torch_dtype == "bf16":
            return torch.bfloat16
        if self.torch_dtype == "fp16":
            return torch.float16
        return torch.float32

    def _load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=self.trust_remote_code)
        kwargs = {
            "trust_remote_code": self.trust_remote_code,
            "torch_dtype": self._torch_dtype(),
        }
        if self.device_map:
            kwargs["device_map"] = self.device_map
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)
        if not self.device_map and self.device.startswith("cuda"):
            self.model = self.model.cuda()
        self.model.eval()

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        import torch

        self._load()
        assert self.model is not None
        assert self.tokenizer is not None
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        if getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prefix = f"{system_prompt}\n\n" if system_prompt else ""
            text = f"{prefix}{prompt}"
        inputs = self.tokenizer(text, return_tensors="pt")
        if self.device.startswith("cuda") and not self.device_map:
            inputs = {key: value.cuda() for key, value in inputs.items()}
        with torch.no_grad():
            gen_config = copy.deepcopy(self.model.generation_config)
            gen_config.max_new_tokens = self.max_new_tokens
            gen_config.do_sample = False
            gen_config.pad_token_id = self.tokenizer.eos_token_id
            gen_config.eos_token_id = self.tokenizer.eos_token_id
            for name in ("max_length", "temperature", "top_p"):
                if hasattr(gen_config, name):
                    setattr(gen_config, name, None)
            outputs = self.model.generate(
                **inputs,
                generation_config=gen_config,
            )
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
