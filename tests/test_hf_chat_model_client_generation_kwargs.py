import unittest

import torch
from transformers.tokenization_utils_base import BatchEncoding

from te_msi.pipeline.model_client import HFChatModelClient


class _FakeTokenizer:
    eos_token_id = 2
    pad_token_id = None
    chat_template = "{% for message in messages %}{{ message.content }}{% endfor %}"

    def __init__(self) -> None:
        self.last_decoded = None

    def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None, tokenize=False):
        del add_generation_prompt, tokenize
        if return_tensors == "pt":
            return torch.tensor([[10, 11, 12]], dtype=torch.long)
        return "\n".join(message["content"] for message in messages)

    def __call__(self, text, return_tensors="pt"):
        del text, return_tensors
        return {"input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long)}

    def decode(self, generated_ids, skip_special_tokens=True):
        del generated_ids, skip_special_tokens
        return "decoded response"


class _FakeBatchTemplateTokenizer(_FakeTokenizer):
    def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None, tokenize=False):
        del messages, add_generation_prompt, return_tensors, tokenize
        return BatchEncoding(
            {
                "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            }
        )


class _FakeEmbeddings:
    def __init__(self, device: torch.device) -> None:
        self.weight = torch.empty(1, device=device)


class _FakeModel:
    def __init__(self, device: torch.device) -> None:
        self.embedding_device = device
        self.generate_kwargs = None
        self.generate_input_device = None
        self.generation_config = type(
            "GenerationConfig",
            (),
            {
                "max_length": 4096,
                "temperature": 0.6,
                "top_p": 0.9,
                "top_k": 50,
            },
        )()

    def get_input_embeddings(self):
        return _FakeEmbeddings(self.embedding_device)

    def parameters(self):
        return iter([torch.empty(1, device=self.embedding_device)])

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        self.generate_input_device = kwargs["input_ids"].device
        return torch.tensor([[10, 11, 12, 99, 100]], device=kwargs["input_ids"].device)


class HFChatModelClientGenerationKwargsTest(unittest.TestCase):
    def test_resolve_dtype_accepts_common_aliases(self):
        self.assertEqual(HFChatModelClient("x", torch_dtype="bf16")._resolve_dtype(), torch.bfloat16)
        self.assertEqual(HFChatModelClient("x", torch_dtype="bfloat16")._resolve_dtype(), torch.bfloat16)
        self.assertEqual(HFChatModelClient("x", torch_dtype="fp16")._resolve_dtype(), torch.float16)
        self.assertEqual(HFChatModelClient("x", torch_dtype="float16")._resolve_dtype(), torch.float16)
        self.assertEqual(HFChatModelClient("x", torch_dtype="fp32")._resolve_dtype(), torch.float32)
        self.assertEqual(HFChatModelClient("x", torch_dtype="float32")._resolve_dtype(), torch.float32)
        self.assertEqual(HFChatModelClient("x", torch_dtype="auto")._resolve_dtype(), "auto")

    def test_generate_uses_deterministic_kwargs_without_sampling_or_max_length(self):
        client = HFChatModelClient("fake", max_new_tokens=123)
        client.model = _FakeModel(torch.device("cpu"))
        client.tokenizer = _FakeTokenizer()

        result = client.generate("hello", system_prompt="system")

        self.assertEqual(result, "decoded response")
        kwargs = client.model.generate_kwargs
        self.assertEqual(kwargs["max_new_tokens"], 123)
        self.assertFalse(kwargs["do_sample"])
        self.assertEqual(kwargs["eos_token_id"], 2)
        self.assertEqual(kwargs["pad_token_id"], 2)
        self.assertNotIn("generation_config", kwargs)
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("top_p", kwargs)
        self.assertNotIn("top_k", kwargs)
        self.assertNotIn("max_length", kwargs)
        self.assertIsNone(client.model.generation_config.max_length)
        self.assertIsNone(client.model.generation_config.temperature)
        self.assertIsNone(client.model.generation_config.top_p)
        self.assertIsNone(client.model.generation_config.top_k)

    def test_generate_moves_inputs_to_model_input_device(self):
        device = torch.device("cpu")
        client = HFChatModelClient("fake", max_new_tokens=8)
        client.model = _FakeModel(device)
        client.tokenizer = _FakeTokenizer()

        client.generate("hello")

        self.assertEqual(client.model.generate_input_device, device)

    def test_generate_accepts_chat_template_batch_encoding_outputs(self):
        client = HFChatModelClient("fake", max_new_tokens=8)
        client.model = _FakeModel(torch.device("cpu"))
        client.tokenizer = _FakeBatchTemplateTokenizer()

        result = client.generate("hello")

        self.assertEqual(result, "decoded response")
        self.assertIn("attention_mask", client.model.generate_kwargs)
        self.assertEqual(client.model.generate_kwargs["input_ids"].shape, torch.Size([1, 3]))


if __name__ == "__main__":
    unittest.main()
