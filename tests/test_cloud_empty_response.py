from types import SimpleNamespace

from te_msi.pipeline.model_client import OpenAIChatModelClient
from te_msi.utility.cache import JSONLCache


class _EmptyCompletions:
    def create(self, **kwargs):
        del kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])


class _EventuallyNonEmptyCompletions:
    def __init__(self) -> None:
        self.calls = 0

    def create(self, **kwargs):
        del kwargs
        self.calls += 1
        content = "" if self.calls == 1 else "usable answer"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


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


def test_empty_cloud_completion_retries_before_succeeding(tmp_path) -> None:
    cache = JSONLCache(tmp_path / "responses.jsonl")
    completions = _EventuallyNonEmptyCompletions()
    client = OpenAIChatModelClient(
        api_key="test", model="test", cache=cache, retry_backoff_seconds=0,
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    assert client.generate("prompt") == "usable answer"
    assert completions.calls == 2
    assert client.diagnostics()["empty_completions"] == 1
    assert cache.diagnostics()["entries"] == 1
