from types import SimpleNamespace

from te_msi.pipeline.model_client import OpenAIChatModelClient
from te_msi.utility.cache import JSONLCache


class _EmptyCompletions:
    def create(self, **kwargs):
        del kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])


def test_empty_cloud_completion_is_not_cached(tmp_path) -> None:
    cache = JSONLCache(tmp_path / "responses.jsonl")
    client = OpenAIChatModelClient(
        api_key="test", model="test", cache=cache,
        client=SimpleNamespace(chat=SimpleNamespace(completions=_EmptyCompletions())),
    )
    try:
        client.generate("prompt")
    except RuntimeError as exc:
        assert "empty completion" in str(exc).lower()
    else:
        raise AssertionError("Blank cloud completion must fail")
    assert cache.diagnostics()["entries"] == 0
