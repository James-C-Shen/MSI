from types import SimpleNamespace
import json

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


def test_empty_cloud_completion_can_capture_raw_response_without_prompt(tmp_path, monkeypatch) -> None:
    raw_log = tmp_path / "raw_response.jsonl"
    monkeypatch.setenv("MSI_RAW_CLOUD_RESPONSE_LOG", str(raw_log))
    client = OpenAIChatModelClient(
        api_key="test", model="test", max_retries=0,
        client=SimpleNamespace(chat=SimpleNamespace(completions=_EmptyCompletions())),
    )
    try:
        client.generate("sensitive prompt must not be logged")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Blank cloud completion must fail")
    record = json.loads(raw_log.read_text(encoding="utf-8"))
    assert record["request_prompt_characters"] == len("sensitive prompt must not be logged")
    assert "sensitive prompt must not be logged" not in raw_log.read_text(encoding="utf-8")
    assert "response" in record
