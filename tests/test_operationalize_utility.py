from __future__ import annotations

import json
from types import SimpleNamespace

from te_msi.baseline.operationalize_utility import (
    OPEN_UTILITY_SYSTEM_PROMPT,
    OperationalizeOpenUtilityJudge,
    evaluate_dataset_utility,
)
from te_msi.utility.cache import JSONLCache


class FakeCompletions:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            model="gpt-4o-test",
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"Result": "PASS", "Reason": "complete"})))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3, total_tokens=13),
        )


class FakeClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions())


def test_open_utility_matches_baseline_prompt_and_uses_cache(tmp_path) -> None:
    client = FakeClient()
    judge = OperationalizeOpenUtilityJudge(
        api_key="test",
        client=client,
        cache=JSONLCache(tmp_path / "utility.jsonl"),
        sleep_fn=lambda _: None,
    )

    first = judge.judge("user prompt", "reference answer", "candidate answer")
    second = judge.judge("user prompt", "reference answer", "candidate answer")

    assert first["utility"] == 1.0
    assert second == first
    assert len(client.chat.completions.calls) == 1
    request = client.chat.completions.calls[0]
    assert request["messages"][0]["content"] == OPEN_UTILITY_SYSTEM_PROMPT
    assert "<user_message>user prompt</user_message>" in request["messages"][1]["content"]
    assert "<response_A>reference answer</response_A>" in request["messages"][1]["content"]
    assert "<response_B>candidate answer</response_B>" in request["messages"][1]["content"]
    assert judge.diagnostics()["cache"] == {"entries": 1, "hits": 1, "misses": 1, "writes": 1}


def test_closed_dataset_uses_official_choice_without_open_judge() -> None:
    row = {
        "dataset": "casehold",
        "gold": {"options": ["holding A", "holding B"], "correct_choice": 1},
    }
    result = evaluate_dataset_utility(row, "Option B", open_judge=None)
    assert result["estimator"] == "official_multiple_choice_accuracy_v1"
    assert result["passed"] is True
    assert result["utility"] == 1.0
