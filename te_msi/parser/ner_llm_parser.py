from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from te_msi.parser.few_shot_examples import render_few_shot_examples
from te_msi.parser.gliner_extractor import DEFAULT_GLINER_MODEL, GLiNERCandidateExtractor
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.parser.task_parser import RuleBasedTaskParser
from te_msi.schemas import InformationUnit, Task


DEFAULT_LOCAL_MODEL_PATH = "/home/shenchenxi/LLaDA-8B-Instruct"


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        ...


@dataclass
class TransformersLLMClient:
    model_path: str = DEFAULT_LOCAL_MODEL_PATH
    max_new_tokens: int = 768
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
            "do_sample": self.temperature > 0,
        }
        if self.temperature > 0:
            generation_kwargs["temperature"] = self.temperature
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
        gliner_device: str = "auto",
        use_llm: bool = True,
        use_few_shot: bool = True,
    ) -> None:
        self.llm_client = llm_client if llm_client is not None or not use_llm else TransformersLLMClient()
        self.fallback_parser = fallback_parser or RuleInformationParser()
        self.use_llm = use_llm
        self.use_few_shot = use_few_shot
        self.candidate_extractor = candidate_extractor or GLiNERCandidateExtractor(
            model_name=gliner_model_name,
            threshold=gliner_threshold,
            device=gliner_device,
            fallback_parser=self.fallback_parser,
        )

    def preload(self) -> None:
        if hasattr(self.candidate_extractor, "preload"):
            self.candidate_extractor.preload()
        if self.use_llm and self.llm_client is not None and hasattr(self.llm_client, "preload"):
            self.llm_client.preload()

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        _, units = self.parse_with_task(prompt, task)
        return units

    def parse_with_task(self, prompt: str, task: Task) -> tuple[Task, list[InformationUnit]]:
        local_task = self._infer_local_task(prompt, task)
        candidates = self.candidate_extractor.parse(prompt, local_task)
        if not self.use_llm:
            return local_task, candidates
        if self.llm_client is None:
            return local_task, candidates
        llm_prompt = self._build_llm_prompt(prompt, local_task, candidates)
        try:
            raw = self.llm_client.generate(llm_prompt)
            llm_task, units = self._parse_llm_json(raw, local_task)
        except Exception:
            return local_task, candidates
        return llm_task, self._merge_units(candidates, units)

    def _infer_local_task(self, prompt: str, task: Task) -> Task:
        task_type = None if task.task_type == "general_qa" else task.task_type
        instruction = None if self._is_placeholder_instruction(task.instruction) else task.instruction
        return RuleBasedTaskParser().parse(
            prompt=prompt,
            task_id=task.task_id,
            task_type=task_type,
            instruction=instruction,
            threshold=task.utility_threshold,
        )

    def _build_llm_prompt(self, prompt: str, task: Task, candidates: list[InformationUnit]) -> str:
        candidate_payload = [
            {
                "uid": unit.uid,
                "text": unit.text,
                "category": unit.category,
                "privacy_risk": unit.privacy_risk,
                "task_dependency": unit.task_dependency,
            }
            for unit in candidates
        ]
        few_shot_block = f"\n\n{render_few_shot_examples()}" if self.use_few_shot else ""
        return (
            "Identify the task category and parse the prompt into Information Units.\n"
            "The task_type should be a concise snake_case category inferred from the prompt, "
            "such as medical_recommendation, medical_diagnosis, financial_advice, legal_consultation, "
            "travel_planning, study_planning, document_polishing, or general_qa. You may create a better "
            "snake_case category when these do not fit.\n"
            "Return strict JSON with this schema:\n"
            "{\n"
            '  "task": {"task_type": "...", "instruction": "..."},\n'
            '  "information_units": [\n'
            '    {"id": "I1", "raw_content": "...", "semantic_category": "...", '
            '"privacy_risk": 0.0, "task_dependency": 0.0}\n'
            "  ]\n"
            "}\n"
            "For this extraction stage, privacy_risk and task_dependency must be 0.0.\n"
            "Always include the user's task goal/instruction as one Information Unit, "
            'usually with semantic_category "task goal" or "任务". Do not return only '
            "background entities when the prompt asks for advice, planning, polishing, or analysis.\n"
            "Use the NER/rule candidates as evidence, and add missing task-goal units when needed.\n\n"
            f"{few_shot_block}\n\n"
            f"Seed task type: {task.task_type}\n"
            f"Seed instruction: {task.instruction}\n"
            f"Prompt: {prompt}\n"
            f"NER candidates: {json.dumps(candidate_payload, ensure_ascii=False)}"
        )

    def _parse_llm_json(self, raw: str, seed_task: Task) -> tuple[Task, list[InformationUnit]]:
        payload = json.loads(self._extract_json_payload(raw))
        if isinstance(payload, list):
            return seed_task, self._parse_units(payload)

        task_payload = payload.get("task", {})
        parsed_task = Task(
            task_id=seed_task.task_id,
            task_type=task_payload.get("task_type") or seed_task.task_type,
            instruction=self._choose_instruction(task_payload.get("instruction"), seed_task.instruction),
            domain=seed_task.domain,
            utility_threshold=seed_task.utility_threshold,
            metadata=dict(seed_task.metadata),
        )
        units_payload = payload.get("information_units", [])
        return parsed_task, self._parse_units(units_payload)

    def _parse_units(self, payload: list[dict]) -> list[InformationUnit]:
        units: list[InformationUnit] = []
        for index, item in enumerate(payload):
            unit = InformationUnit(
                uid=item.get("id", item.get("uid", f"I{index + 1}")),
                text=item.get("raw_content", item.get("x_i")),
                category=item.get("semantic_category", item.get("c_i")),
                sensitivity=0.0,
                task_dependency=0.0,
            )
            units.append(unit)
        return units

    def _merge_units(self, candidates: list[InformationUnit], llm_units: list[InformationUnit]) -> list[InformationUnit]:
        if not llm_units:
            return candidates

        merged: list[InformationUnit] = []
        seen: set[str] = set()
        by_text = {unit.raw_content: unit for unit in llm_units}
        for candidate in candidates:
            unit = by_text.get(candidate.raw_content, candidate)
            key = unit.raw_content
            if key in seen:
                continue
            merged.append(unit)
            seen.add(key)

        for unit in llm_units:
            key = unit.raw_content
            if key in seen or self._is_text_covered(key, seen):
                continue
            merged.append(unit)
            seen.add(key)

        for index, unit in enumerate(merged, start=1):
            unit.uid = f"I{index}"
            unit.sensitivity = 0.0
            unit.task_dependency = 0.0
        return merged

    def _is_text_covered(self, text: str, seen: set[str]) -> bool:
        return any(text in existing or existing in text for existing in seen)

    def _choose_instruction(self, llm_instruction: str | None, seed_instruction: str) -> str:
        if llm_instruction and not self._is_placeholder_instruction(llm_instruction):
            return llm_instruction
        return seed_instruction

    def _is_placeholder_instruction(self, instruction: str | None) -> bool:
        if not instruction:
            return True
        normalized = instruction.strip().lower()
        return normalized in {"answer the user request", "answer user request", "回答用户请求"}

    def _extract_json_payload(self, raw: str) -> str:
        stripped = raw.strip()
        if (stripped.startswith("[") and stripped.endswith("]")) or (
            stripped.startswith("{") and stripped.endswith("}")
        ):
            return stripped
        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", stripped)
        if not match:
            raise ValueError("LLM output does not contain a JSON payload")
        return match.group(0)
