from __future__ import annotations

from types import SimpleNamespace

from scripts.run_original_operationalize_dm_paired import (
    DeterministicSensitivityComparator,
    apply_transformation,
    build_replacement_map,
    restore_response,
)
from te_msi.baseline.paired_protocol import ReferenceResponseStore
from te_msi.pipeline.model_client import OpenAIChatModelClient, cloud_thinking_extra_body


def test_original_replacement_and_restore_semantics() -> None:
    redact = {"Alice": "[NAME1]", "Paris": "[LOCATION1]"}
    abstract = {"Alice": "a person", "Paris": "a city"}
    variants = {"Alice": ["Alice"], "Paris": ["Paris"]}
    mapping = build_replacement_map(
        {"Alice": "redact", "Paris": "abstract"}, redact, abstract, variants
    )
    masked = apply_transformation("Alice lives in Paris.", mapping)
    assert masked == "[NAME1] lives in a city."
    assert restore_response("Answer: [NAME1] visited a city.", mapping) == "Answer: Alice visited Paris."


def test_reference_store_is_sample_id_keyed(tmp_path) -> None:
    path = tmp_path / "reference.jsonl"
    store = ReferenceResponseStore(path)
    store.put(
        sample_id="medqa_1",
        dataset="medqa",
        prompt="question",
        response="answer",
        model="deepseek-v4-pro",
        base_url="https://example/v1",
        thinking_mode="disabled",
    )
    reloaded = ReferenceResponseStore(path)
    assert reloaded.get("medqa_1")["response"] == "answer"


def test_deepseek_non_thinking_body_is_emitted() -> None:
    calls = []
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: (
                    calls.append(kwargs)
                    or SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
                    )
                )
            )
        )
    )
    model = OpenAIChatModelClient(
        api_key="test",
        model="deepseek-v4-pro",
        client=client,
        max_tokens=16,
        extra_body=cloud_thinking_extra_body("disabled"),
    )
    assert model.generate("hello") == "ok"
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_deterministic_sensitivity_prefers_redaction() -> None:
    comparator = DeterministicSensitivityComparator()
    assert comparator("[NAME1]", "Alice") == "[NAME1]"
