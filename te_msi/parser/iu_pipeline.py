from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol
import warnings

from te_msi.categories import normalize_information_units, summarize_category_normalization
from te_msi.parser.legal_casehold_parser import LegalCaseHOLDTemplateParser
from te_msi.parser.legal_parser import GenericLegalParser, LegalDomainDetector
from te_msi.parser.gliner_policy import AdaptiveGLiNERPolicy
from te_msi.parser.merger import InformationUnitMergerValidator
from te_msi.parser.medical_template_parser import MedicalTemplateParser
from te_msi.parser.regex_extractor import RegexInformationExtractor
from te_msi.parser.task_parser import RuleBasedTaskParser
from te_msi.schemas import InformationUnit, Task


class UnitExtractor(Protocol):
    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        ...


class SemanticParser(Protocol):
    def parse(self, prompt: str, task: Task, candidates: list[InformationUnit]) -> tuple[Task, list[InformationUnit]]:
        ...


@dataclass
class InformationUnitPipeline:
    """Regex + GLiNER + Llama semantic parser + merger/validator pipeline."""

    regex_extractor: UnitExtractor = field(default_factory=RegexInformationExtractor)
    gliner_extractor: UnitExtractor | None = None
    semantic_parser: SemanticParser | None = None
    merger: InformationUnitMergerValidator = field(default_factory=InformationUnitMergerValidator)
    task_parser: RuleBasedTaskParser = field(default_factory=RuleBasedTaskParser)
    medical_template_parser: MedicalTemplateParser = field(default_factory=MedicalTemplateParser)
    legal_casehold_parser: LegalCaseHOLDTemplateParser = field(default_factory=LegalCaseHOLDTemplateParser)
    legal_domain_detector: LegalDomainDetector = field(default_factory=LegalDomainDetector)
    generic_legal_parser: GenericLegalParser = field(default_factory=GenericLegalParser)
    strict_category_normalization: bool = False
    max_unknown_category_rate: float = 0.01
    gliner_policy: AdaptiveGLiNERPolicy = field(default_factory=AdaptiveGLiNERPolicy)

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_unknown_category_rate <= 1.0:
            raise ValueError("max_unknown_category_rate must be between 0 and 1")

    def preload(self) -> None:
        if hasattr(self.regex_extractor, "preload"):
            self.regex_extractor.preload()
        if self.gliner_extractor is not None and hasattr(self.gliner_extractor, "preload"):
            try:
                self.gliner_extractor.preload()
            except Exception as exc:
                warnings.warn(
                    "GLiNER preload failed; continuing with Regex and Llama semantic parsing only. "
                    f"Reason: {exc}",
                    RuntimeWarning,
                )
                self.gliner_extractor = None
        if self.semantic_parser is not None and hasattr(self.semantic_parser, "preload"):
            self.semantic_parser.preload()

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        _, units = self.parse_with_task(prompt, task)
        return units

    def parse_with_task(self, prompt: str, task: Task) -> tuple[Task, list[InformationUnit]]:
        template_result = self.medical_template_parser.parse(prompt, task)
        if template_result is not None:
            template_task, template_units = template_result
            regex_units = self.regex_extractor.parse(prompt, template_task)
            regex_units = [unit for unit in regex_units if unit.semantic_category != "prompt_content"]
            units = self.merger.merge(prompt, template_units + regex_units, [], [])
            return self._normalize_output(template_task, units)
        if self.legal_domain_detector.is_legal_text(prompt):
            legal_task, legal_units = self.generic_legal_parser.parse(prompt, task)
            regex_units = self.regex_extractor.parse(prompt, legal_task)
            regex_units = [unit for unit in regex_units if unit.semantic_category != "prompt_content"]
            gliner_units = self._extract_gliner(prompt, legal_task, legal_units + regex_units)
            units = self.merger.merge(prompt, legal_units + regex_units, gliner_units, [])
            return self._normalize_output(legal_task, units)

        local_task = self._infer_local_task(prompt, task)
        regex_units = self.regex_extractor.parse(prompt, local_task)
        gliner_units = self._extract_gliner(prompt, local_task, regex_units)
        candidates = self.merger.merge(prompt, regex_units, gliner_units, [])

        semantic_task = local_task
        semantic_units: list[InformationUnit] = []
        if self.semantic_parser is not None and not self._has_enough_information(candidates):
            try:
                semantic_task, semantic_units = self.semantic_parser.parse(prompt, local_task, candidates)
            except Exception:
                semantic_task, semantic_units = local_task, []

        units = self.merger.merge(prompt, regex_units, gliner_units, semantic_units)
        return self._normalize_output(semantic_task, units)

    def _extract_gliner(
        self,
        prompt: str,
        task: Task,
        deterministic_units: list[InformationUnit],
    ) -> list[InformationUnit]:
        if self.gliner_extractor is None:
            task.metadata["gliner_invocation"] = {
                "invoked": False,
                "reason": "backend_disabled",
                "deterministic_unit_count": len(deterministic_units),
                "precise_unit_count": 0,
                "model_call_count": 0,
            }
            return []
        decision = self.gliner_policy.decide(prompt, task, deterministic_units)
        task.metadata["gliner_invocation"] = {**decision.to_dict(), "model_call_count": 0}
        if not decision.invoke:
            return []
        units = self.gliner_extractor.parse(prompt, task)
        prediction_metadata = getattr(self.gliner_extractor, "last_prediction_metadata", {}) or {}
        task.metadata["gliner_invocation"]["model_call_count"] = int(
            prediction_metadata.get("window_count", 1)
        )
        return units

    def _normalize_output(self, task: Task, units: list[InformationUnit]) -> tuple[Task, list[InformationUnit]]:
        normalized = normalize_information_units(
            units,
            domain=task.domain,
            task_type=task.task_type,
            strict=self.strict_category_normalization,
            copy_units=False,
        )
        summary = summarize_category_normalization(normalized)
        task.metadata["category_normalization_summary"] = summary
        if summary["unknown_rate"] > self.max_unknown_category_rate:
            warnings.warn(
                "Information Unit category unknown rate exceeds threshold: "
                f"unknown_rate={summary['unknown_rate']:.4f}, "
                f"max_unknown_rate={self.max_unknown_category_rate:.4f}",
                RuntimeWarning,
                stacklevel=2,
            )
        return task, normalized

    def _infer_local_task(self, prompt: str, task: Task) -> Task:
        task_type = None if task.task_type == "general_qa" else task.task_type
        instruction = None if self._is_placeholder_instruction(task.instruction) else task.instruction
        return self.task_parser.parse(
            prompt=prompt,
            task_id=task.task_id,
            task_type=task_type,
            instruction=instruction,
            threshold=task.utility_threshold,
        )

    def _is_placeholder_instruction(self, instruction: str | None) -> bool:
        if not instruction:
            return True
        normalized = instruction.strip().lower()
        return normalized in {"answer the user request", "answer user request", "回答用户请求"}

    def _has_enough_information(self, units: list[InformationUnit]) -> bool:
        has_task_goal = any(unit.semantic_category in {"task_goal", "task goal", "任务", "浠诲姟"} for unit in units)
        has_content = any(unit.semantic_category not in {"task_goal", "task goal", "任务", "浠诲姟"} for unit in units)
        return has_task_goal and has_content
