from __future__ import annotations

from dataclasses import dataclass, field

from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.schemas import InformationUnit, Task


@dataclass
class RegexInformationExtractor:
    """Deterministic span extractor for high-precision IU candidates."""

    rule_parser: RuleInformationParser = field(default_factory=RuleInformationParser)

    def preload(self) -> None:
        return None

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        units = self.rule_parser.parse(prompt, task)
        for unit in units:
            unit.metadata["source"] = "regex"
            unit.sensitivity = 0.0
            unit.task_dependency = 0.0
        return units
