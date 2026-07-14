from pathlib import Path

from te_msi.audit.environment_recording import collect_experiment_environment, tokenizer_offset_smoke_test, write_environment_record


class TinyTokenizer:
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(0, 1), (2, len(text))]}


def test_environment_record_is_secret_free_and_serializable(tmp_path: Path) -> None:
    record = collect_experiment_environment(model_path=None, device="cpu", global_threshold=0.45, per_label_thresholds={"symptom": 0.4})
    output = tmp_path / "environment.json"
    write_environment_record(record, output)
    loaded = output.read_text(encoding="utf-8")
    assert "python_version" in loaded
    assert "API_KEY" not in loaded
    assert record["global_threshold"] == 0.45


def test_tokenizer_offset_smoke_test_checks_bounds() -> None:
    result = tokenizer_offset_smoke_test(TinyTokenizer(), "A cough")
    assert result["valid"]
    assert result["offset_count"] == 2
