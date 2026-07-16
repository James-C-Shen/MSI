import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from te_msi import Task
from te_msi.parser.gliner_extractor import (
    DEFAULT_GLINER_ENTITY_LABELS,
    GLiNERCandidateExtractor,
)
from te_msi.parser.ner_llm_parser import NERLLMInformationParser, TransformersLLMClient


class FakeGLiNERModel:
    def __init__(self):
        self.device = None

    def to(self, device):
        self.device = device
        return self

    def predict_entities(self, text, labels, threshold=0.5):
        return [
            {"text": "Alice", "label": "person", "start": 0, "end": 5, "score": 0.92},
            {"text": "50,000 USD", "label": "asset", "start": 10, "end": 20, "score": 0.88},
            {"text": "low risk", "label": "risk preference", "start": 35, "end": 43, "score": 0.81},
        ]


class LazyFakeGLiNERExtractor(GLiNERCandidateExtractor):
    def __init__(self):
        super().__init__()
        self.loaded = False

    def _load_model(self):
        self.loaded = True
        self.model = FakeGLiNERModel()
        return self.model


class PreloadableLLMClient:
    def __init__(self):
        self.loaded = False

    def preload(self) -> None:
        self.loaded = True

    def generate(self, prompt: str) -> str:
        return """
        {
          "task": {"task_type": "financial_advice", "instruction": "give investment advice"},
          "information_units": []
        }
        """


class BadChineseGLiNERModel:
    def predict_entities(self, text, labels, threshold=0.5):
        return [
            {"text": "赵女士有50万元闲置资金", "label": "person", "start": 0, "end": 11, "score": 0.91},
        ]


class RepeatedAndStructuralGLiNERModel:
    def predict_entities(self, text, labels, threshold=0.5):
        return [
            {"text": "Alice", "label": "person", "start": 0, "end": 5, "score": 0.95},
            {"text": "patient", "label": "person", "start": 10, "end": 17, "score": 0.90},
            {"text": "Alice", "label": "person", "start": 22, "end": 27, "score": 0.94},
            {"text": "Which treatment?", "label": "task goal", "start": 29, "end": 45, "score": 0.99},
            {"text": "physician", "label": "medical institution", "start": 47, "end": 56, "score": 0.92},
        ]


class WindowAwareGLiNERModel:
    def __init__(self):
        self.calls = []

    def predict_entities(self, text, labels, threshold=0.5):
        self.calls.append(text)
        start = text.find("TailCorp")
        if start < 0:
            return []
        return [{
            "text": "TailCorp", "label": "organization",
            "start": start, "end": start + len("TailCorp"), "score": 0.91,
        }]


class PostprocessingGLiNERModel:
    def predict_entities(self, text, labels, threshold=0.5):
        values = [
            ("HOLDING", "legal party", 0.99),
            ("vital signs", "symptom", 0.93),
            ("current medications", "medication", 0.92),
            ("Laboratory studies", "lab result", 0.91),
            ("Sales Manager", "person", 0.94),
        ]
        entities = []
        for value, label, score in values:
            start = text.find(value)
            if start >= 0:
                entities.append({
                    "text": value, "label": label, "start": start,
                    "end": start + len(value), "score": score,
                })
        return entities


class EmptyLLMClient:
    def __init__(self):
        self.prompt = ""

    def generate(self, prompt: str) -> str:
        self.prompt = prompt
        return """
        {
          "task": {"task_type": "financial_advice", "instruction": "give investment advice"},
          "information_units": []
        }
        """


class FailingLLMClient:
    def generate(self, prompt: str) -> str:
        raise AssertionError("LLM should not be called")


class RecordingTokenizer:
    eos_token_id = 2


class RecordingPipeline:
    def __init__(self):
        self.tokenizer = RecordingTokenizer()
        self.kwargs = None

    def __call__(self, messages, **kwargs):
        self.kwargs = kwargs
        return [{"generated_text": [{"role": "assistant", "content": "{}"}]}]


class GLiNERCandidateExtractorTests(unittest.TestCase):
    def test_default_entity_labels_exclude_structural_spans(self):
        self.assertNotIn("task goal", DEFAULT_GLINER_ENTITY_LABELS)
        self.assertNotIn("document content", DEFAULT_GLINER_ENTITY_LABELS)

    def test_gliner_preload_moves_model_to_configured_device(self):
        model = FakeGLiNERModel()
        extractor = GLiNERCandidateExtractor(model=model, device="cuda")

        extractor.preload()

        self.assertEqual(model.device, "cuda")

    def test_llm_cuda_device_uses_pipeline_device_instead_of_auto_device_map(self):
        client = TransformersLLMClient(model_path="/tmp/model", device="cuda", device_map="auto", torch_dtype="auto")

        kwargs = client._pipeline_kwargs()

        self.assertEqual(kwargs["device"], 0)
        self.assertNotIn("device_map", kwargs)
        self.assertEqual(kwargs["dtype"], "auto")

    def test_llm_generation_no_warning_parameters(self):
        client = TransformersLLMClient(model_path="/tmp/model", temperature=0.0)
        pipeline = RecordingPipeline()
        client._pipeline = pipeline

        client.generate("hello")

        self.assertEqual(
            pipeline.kwargs,
            {
                "max_new_tokens": 256,
                "do_sample": False,
                "pad_token_id": 2,
                "eos_token_id": 2,
            },
        )

    def test_llm_model_path_resolves_accidental_hf_download_cache_path(self):
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
            cache_download = root / ".cache" / "huggingface" / "download"
            cache_download.mkdir(parents=True)
            client = TransformersLLMClient(model_path=str(cache_download))

            self.assertEqual(client._resolve_model_dir(), root)

    def test_gliner_entities_are_converted_to_information_units(self):
        task = Task("demo", "financial_advice", "give investment advice")
        extractor = GLiNERCandidateExtractor(model=FakeGLiNERModel(), labels=["person", "asset", "risk preference"])

        units = extractor.parse("Alice has 50,000 USD and prefers low risk.", task)

        self.assertEqual(
            [(unit.uid, unit.raw_content, unit.semantic_category) for unit in units],
            [
                ("I1", "Alice", "person_name"),
                ("I2", "50,000 USD", "asset"),
                ("I3", "low risk", "risk_preference"),
            ],
        )
        self.assertTrue(all(unit.privacy_risk == 0.0 for unit in units))
        self.assertTrue(all(unit.task_dependency == 0.0 for unit in units))

    def test_gliner_keeps_repeated_named_entities_and_filters_structural_or_role_entities(self):
        prompt = "Alice met patient and Alice. Which treatment? physician"
        extractor = GLiNERCandidateExtractor(
            model=RepeatedAndStructuralGLiNERModel(),
            include_fallback=False,
        )

        units = extractor.parse(prompt, Task("demo", "medical_diagnosis", "answer"))

        self.assertEqual(
            [(unit.raw_content, unit.semantic_category, unit.start, unit.end) for unit in units],
            [
                ("Alice", "person_name", 0, 5),
                ("Alice", "person_name", 22, 27),
            ],
        )

    def test_gliner_windows_long_prompts_and_restores_global_spans(self):
        model = WindowAwareGLiNERModel()
        prompt = " ".join([f"token{i}" for i in range(180)] + ["TailCorp"])
        extractor = GLiNERCandidateExtractor(
            model=model,
            include_fallback=False,
            window_tokens=64,
            window_overlap_tokens=8,
        )

        units = extractor.parse(prompt, Task("demo", "open_ended_chat", "answer"))

        self.assertGreater(len(model.calls), 1)
        self.assertEqual([(unit.raw_content, unit.start, unit.end) for unit in units], [
            ("TailCorp", prompt.index("TailCorp"), len(prompt)),
        ])
        self.assertEqual(units[0].metadata["gliner_score"], 0.91)
        self.assertTrue(units[0].metadata["gliner_windowed"])

    def test_gliner_filters_templates_and_low_information_labels_and_repairs_medical_category(self):
        prompt = (
            "<HOLDING> vital signs current medications Laboratory studies "
            "Sales Manager"
        )
        extractor = GLiNERCandidateExtractor(
            model=PostprocessingGLiNERModel(),
            include_fallback=False,
        )

        units = extractor.parse(
            prompt,
            Task("demo", "medical_diagnosis", "answer", domain="medical"),
        )

        self.assertEqual(
            [(unit.raw_content, unit.semantic_category) for unit in units],
            [("vital signs", "vital_sign")],
        )

    def test_ner_llm_parser_uses_gliner_candidates_when_llm_misses_units(self):
        task = Task("demo", "general_qa", "answer the user request")
        llm_client = EmptyLLMClient()
        extractor = GLiNERCandidateExtractor(model=FakeGLiNERModel(), labels=["person", "asset", "risk preference"])

        parsed_task, units = NERLLMInformationParser(
            llm_client=llm_client,
            candidate_extractor=extractor,
        ).parse_with_task("Alice has 50,000 USD and prefers low risk.", task)

        self.assertEqual(parsed_task.task_type, "financial_advice")
        self.assertIn('"text": "Alice"', llm_client.prompt)
        self.assertEqual([unit.raw_content for unit in units], ["Alice", "50,000 USD", "low risk"])

    def test_gliner_candidates_are_supplemented_by_rule_candidates(self):
        task = Task("demo", "financial_advice", "给出投资配置建议")
        prompt = "赵女士有50万元闲置资金，希望在未来3年内获得稳健收益，但不希望本金出现大幅亏损，请给出投资配置建议。"
        extractor = GLiNERCandidateExtractor(model=BadChineseGLiNERModel())

        units = extractor.parse(prompt, task)

        self.assertEqual(
            [(unit.raw_content, unit.semantic_category) for unit in units],
            [
                ("赵女士", "姓名"),
                ("50万元闲置资金", "资产"),
                ("未来3年内", "时间"),
                ("稳健收益", "投资目标"),
                ("本金出现大幅亏损", "风险约束"),
                ("给出投资配置建议", "任务"),
            ],
        )

    def test_ner_llm_parser_can_skip_llm_for_fast_candidate_debugging(self):
        task = Task("demo", "financial_advice", "give investment advice")
        extractor = GLiNERCandidateExtractor(model=FakeGLiNERModel(), labels=["person", "asset", "risk preference"])

        parsed_task, units = NERLLMInformationParser(
            llm_client=FailingLLMClient(),
            candidate_extractor=extractor,
            use_llm=False,
        ).parse_with_task("Alice has 50,000 USD and prefers low risk.", task)

        self.assertEqual(parsed_task.task_type, "financial_advice")
        self.assertEqual([unit.raw_content for unit in units], ["Alice", "50,000 USD", "low risk"])

    def test_ner_llm_parser_preloads_candidate_extractor_and_llm(self):
        extractor = LazyFakeGLiNERExtractor()
        llm_client = PreloadableLLMClient()
        parser = NERLLMInformationParser(llm_client=llm_client, candidate_extractor=extractor)

        parser.preload()

        self.assertTrue(extractor.loaded)
        self.assertTrue(llm_client.loaded)


if __name__ == "__main__":
    unittest.main()
