import json
from types import SimpleNamespace

from te_msi.audit.attack_backends import FakeAttackBackend, HFAttackBackend, OpenAICompatibleAttackBackend


def test_fake_backend_is_deterministic():
    backend = FakeAttackBackend(["one", "two"])
    assert backend.generate("s", "u", temperature=0, max_tokens=10, seed=1) == "one"
    assert backend.generate("s", "u", temperature=0, max_tokens=10, seed=1) == "two"


def test_hf_backend_is_lazy_until_preload_or_generate():
    backend = HFAttackBackend("not-loaded")
    assert backend.model is None and backend.tokenizer is None


def test_openai_backend_uses_model_without_exposing_key():
    calls = []
    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs); return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"results": []})))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    backend = OpenAICompatibleAttackBackend("attacker-model", api_key="secret", client=client)
    backend.generate("system", "user", temperature=0, max_tokens=12, seed=42)
    assert calls[0]["model"] == "attacker-model" and "secret" not in repr(backend.__dict__)

