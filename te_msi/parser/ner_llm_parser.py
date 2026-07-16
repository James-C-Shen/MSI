from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from te_msi.parser.gliner_extractor import DEFAULT_GLINER_MODEL, GLiNERCandidateExtractor
from te_msi.parser.gliner_policy import AdaptiveGLiNERPolicy
from te_msi.parser.iu_pipeline import InformationUnitPipeline
from te_msi.parser.legal_casehold_parser import LegalCaseHOLDTemplateParser, LegalLLMSemanticParser
from te_msi.parser.legal_parser import GenericLegalParser
from te_msi.parser.regex_extractor import RegexInformationExtractor
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.parser.semantic_parser import LlamaSemanticParser
from te_msi.schemas import InformationUnit, Task


DEFAULT_LOCAL_MODEL_PATH = "/home/shenchenxi/LLaDA-8B-Instruct"


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        ...


@dataclass
class TransformersLLMClient:
    model_path: str = DEFAULT_LOCAL_MODEL_PATH
    max_new_tokens: int = 256
    temperature: float = 0.0
    device: str = "cuda"
    device_map: str = "auto"
    torch_dtype: str = "auto"
    trust_remote_code: bool = True

    def __post_init__(self) -> None:
        self._pipeline = None

    def preload(self) -> None:
        if self._pipeline is None:
            self._pipeline = self._build_pipeline()

    def generate(self, prompt: str) -> str:
        if self._pipeline is None:
            self._pipeline = self._build_pipeline()
        messages = [
            {
                "role": "system",
                "content": "You identify task type, extract Information Units, and return strict JSON only.",
            },
            {"role": "user", "content": prompt},
        ]
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
        }
        if getattr(self._pipeline.tokenizer, "eos_token_id", None) is not None:
            generation_kwargs["pad_token_id"] = self._pipeline.tokenizer.eos_token_id
            generation_kwargs["eos_token_id"] = self._pipeline.tokenizer.eos_token_id
        self._sanitize_generation_config()
        try:
            result = self._pipeline(messages, **generation_kwargs)
        except Exception:
            rendered = self._render_chat_prompt(prompt)
            result = self._pipeline(rendered, **generation_kwargs)
        generated = result[0]["generated_text"]
        if isinstance(generated, list):
            return generated[-1]["content"]
        if generated.startswith(prompt):
            return generated[len(prompt) :]
        return generated

    def _sanitize_generation_config(self) -> None:
        model = getattr(self._pipeline, "model", None)
        generation_config = getattr(model, "generation_config", None)
        if generation_config is None:
            return
        for name in ("max_length", "temperature", "top_p"):
            if hasattr(generation_config, name):
                setattr(generation_config, name, None)

    def _build_pipeline(self):
        from transformers import pipeline

        model_dir = self._resolve_model_dir()
        return pipeline(
            "text-generation",
            model=str(model_dir),
            tokenizer=str(model_dir),
            trust_remote_code=self.trust_remote_code,
            **self._pipeline_kwargs(),
        )

    def _pipeline_kwargs(self) -> dict:
        kwargs: dict = {"dtype": self.torch_dtype}
        if self.device == "cuda":
            kwargs["device"] = 0
            return kwargs
        if self.device == "cpu":
            kwargs["device"] = -1
            return kwargs
        if self.device == "auto":
            kwargs["device_map"] = self.device_map
            return kwargs
        if self.device_map:
            kwargs["device_map"] = self.device_map
        return kwargs

    def _resolve_model_dir(self) -> Path:
        model_dir = Path(self.model_path)
        if not model_dir.exists():
            raise FileNotFoundError(f"Local model path does not exist: {self.model_path}")
        if self._has_valid_config(model_dir):
            return model_dir

        parts = model_dir.parts
        cache_suffix = (".cache", "huggingface", "download")
        for index in range(0, len(parts) - len(cache_suffix) + 1):
            if tuple(parts[index : index + len(cache_suffix)]) == cache_suffix:
                candidate = Path(*parts[:index])
                if self._has_valid_config(candidate):
                    return candidate

        for candidate in [model_dir.parent, *model_dir.glob("snapshots/*")]:
            if self._has_valid_config(candidate):
                return candidate

        raise ValueError(
            "Invalid local model path. Expected a model directory containing config.json "
            f"with a model_type key, got: {self.model_path}. If you used hf download "
            "--local-dir, pass the local-dir root, not .cache/huggingface/download."
        )

    def _has_valid_config(self, model_dir: Path) -> bool:
        config_path = model_dir / "config.json"
        if not config_path.exists():
            return False
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return bool(config.get("model_type"))

    def _render_chat_prompt(self, prompt: str) -> str:
        return (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
            "You identify task type, extract Information Units, and return strict JSON only."
            "<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
            f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
        )


class NERLLMInformationParser:
    """Two-stage IU parser: local NER candidates, optional local LLM refinement."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        candidate_extractor: GLiNERCandidateExtractor | None = None,
        fallback_parser: RuleInformationParser | None = None,
        gliner_model_name: str = DEFAULT_GLINER_MODEL,
        gliner_threshold: float = 0.45,
        gliner_label_thresholds: dict[str, float] | None = None,
        gliner_device: str = "auto",
        use_llm: bool = True,
        use_few_shot: bool = True,
        enable_gliner: bool = True,
        legal_llm_fallback: bool = False,
        legal_window_before: int = 8,
        legal_window_after: int = 3,
        debug_llm: bool = False,
        adaptive_gliner: bool = True,
    ) -> None:
        self.llm_client = llm_client if llm_client is not None or not use_llm else TransformersLLMClient()
        self.fallback_parser = fallback_parser or RuleInformationParser()
        self.use_llm = use_llm
        self.use_few_shot = use_few_shot
        self.candidate_extractor = candidate_extractor or GLiNERCandidateExtractor(
            model_name=gliner_model_name,
            threshold=gliner_threshold,
            label_thresholds=dict(gliner_label_thresholds or {}),
            device=gliner_device,
            fallback_parser=self.fallback_parser,
            include_fallback=False,
            enabled=enable_gliner,
        )
        self.regex_extractor = RegexInformationExtractor(self.fallback_parser)
        self.semantic_parser = LlamaSemanticParser(self.llm_client if self.use_llm else None, use_few_shot=self.use_few_shot)
        self.legal_semantic_parser = LegalLLMSemanticParser(self.llm_client, debug=debug_llm) if self.use_llm else None
        self.legal_casehold_parser = LegalCaseHOLDTemplateParser(
            legal_llm_fallback=legal_llm_fallback and self.use_llm,
            legal_semantic_parser=self.legal_semantic_parser,
            legal_window_before=legal_window_before,
            legal_window_after=legal_window_after,
            debug_llm=debug_llm,
        )
        self.generic_legal_parser = GenericLegalParser(
            legal_llm_fallback=legal_llm_fallback and self.use_llm,
            legal_semantic_parser=self.legal_semantic_parser,
            debug_llm=debug_llm,
        )
        self.pipeline = InformationUnitPipeline(
            regex_extractor=self.regex_extractor,
            gliner_extractor=self.candidate_extractor,
            semantic_parser=self.semantic_parser if self.use_llm else None,
            legal_casehold_parser=self.legal_casehold_parser,
            generic_legal_parser=self.generic_legal_parser,
            gliner_policy=AdaptiveGLiNERPolicy(enabled=adaptive_gliner),
        )

    def preload(self) -> None:
        self.pipeline.preload()

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        _, units = self.parse_with_task(prompt, task)
        return units

    def parse_with_task(self, prompt: str, task: Task) -> tuple[Task, list[InformationUnit]]:
        return self.pipeline.parse_with_task(prompt, task)

    def _build_llm_prompt(self, prompt: str, task: Task, candidates: list[InformationUnit]) -> str:
        return self.semantic_parser.build_prompt(prompt, task, candidates)

    def _parse_llm_json(self, raw: str, seed_task: Task) -> tuple[Task, list[InformationUnit]]:
        return self.semantic_parser.parse_json(raw, seed_task)
