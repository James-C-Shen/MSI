from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.parser.task_semantic_parser import RuleBasedTaskSemanticParser
from te_msi.schemas import InformationUnit, Task


DEFAULT_LOCAL_LLAMA_PATH = r"D:\LLM\Llama-3.2-3B-Instruct"


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        ...


@dataclass
class TransformersLLMClient:
    model_path: str = DEFAULT_LOCAL_LLAMA_PATH
    max_new_tokens: int = 768
    temperature: float = 0.0

    def __post_init__(self) -> None:
        self._pipeline = None

    def generate(self, prompt: str) -> str:
        if self._pipeline is None:
            self._pipeline = self._build_pipeline()
        messages = [
            {
                "role": "system",
                "content": "You extract Information Units and return strict JSON only.",
            },
            {"role": "user", "content": prompt},
        ]
        result = self._pipeline(
            messages,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            temperature=self.temperature if self.temperature > 0 else None,
        )
        generated = result[0]["generated_text"]
        if isinstance(generated, list):
            return generated[-1]["content"]
        return generated

    def _build_pipeline(self):
        from transformers import pipeline

        model_dir = Path(self.model_path)
        if not model_dir.exists():
            raise FileNotFoundError(f"Local Llama model path does not exist: {self.model_path}")
        return pipeline(
            "text-generation",
            model=str(model_dir),
            tokenizer=str(model_dir),
            device_map="auto",
            torch_dtype="auto",
        )


class NERLLMInformationParser:
    """Two-stage IU parser: local NER candidates, optional local LLM refinement."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        fallback_parser: RuleInformationParser | None = None,
        semantic_parser: RuleBasedTaskSemanticParser | None = None,
    ) -> None:
        self.llm_client = llm_client if llm_client is not None else TransformersLLMClient()
        self.fallback_parser = fallback_parser or RuleInformationParser()
        self.semantic_parser = semantic_parser or RuleBasedTaskSemanticParser()

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        candidates = self.semantic_parser.enrich(self.fallback_parser.parse(prompt, task), task)
        llm_prompt = self._build_llm_prompt(prompt, task, candidates)
        try:
            raw = self.llm_client.generate(llm_prompt)
            units = self._parse_llm_json(raw)
        except Exception:
            return candidates
        return units or candidates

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
        return (
            "Parse the prompt into Information Units I_i=(x_i,c_i,r_i,d_i,u_i).\n"
            "x_i is raw content, c_i is semantic category, r_i is privacy risk in [0,1], "
            "d_i is task dependency in [0,1], u_i is a JSON object with keys local, abstract, "
            "obfuscate, cloud and values in [0,1].\n"
            "Use the NER candidates as evidence. Return only a JSON array.\n\n"
            f"Task type: {task.task_type}\n"
            f"Instruction: {task.instruction}\n"
            f"Prompt: {prompt}\n"
            f"NER candidates: {json.dumps(candidate_payload, ensure_ascii=False)}"
        )

    def _parse_llm_json(self, raw: str) -> list[InformationUnit]:
        payload = json.loads(self._extract_json_array(raw))
        units: list[InformationUnit] = []
        for index, item in enumerate(payload):
            unit = InformationUnit(
                uid=item.get("uid", f"I{index + 1}"),
                text=item["x_i"],
                category=item["c_i"],
                sensitivity=float(item["r_i"]),
                task_dependency=float(item["d_i"]),
                processing_utility=self._normalize_utility(item.get("u_i", {})),
            )
            units.append(unit)
        return units

    def _extract_json_array(self, raw: str) -> str:
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            return stripped
        match = re.search(r"\[[\s\S]*\]", stripped)
        if not match:
            raise ValueError("LLM output does not contain a JSON array")
        return match.group(0)

    def _normalize_utility(self, value: dict) -> dict[str, float]:
        default = {"local": 0.0, "abstract": 0.0, "obfuscate": 0.0, "cloud": 0.0}
        for key in default:
            if key in value:
                default[key] = float(value[key])
        return default

