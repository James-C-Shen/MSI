from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from msi_platform.models import InformationUnit, TaskSpec, TrainingExample
from msi_platform.parser import RuleBasedPromptParser


class JsonlInformationDataset:
    """JSONL dataset interface for future real benchmarks.

    Records may provide explicit `units`; otherwise the current rule parser is
    used as a local fallback so training remains runnable without annotations.
    """

    def __init__(self, path: str | Path, parser: RuleBasedPromptParser | None = None) -> None:
        self.path = Path(path)
        self.parser = parser or RuleBasedPromptParser()

    def __iter__(self) -> Iterator[TrainingExample]:
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                yield self._record_to_example(json.loads(stripped))

    def _record_to_example(self, record: dict) -> TrainingExample:
        task = TaskSpec(
            name=record["task"],
            description=record.get("description", record["task"]),
            utility_threshold=float(record.get("utility_threshold", 0.75)),
        )
        prompt = record.get("prompt", "")
        units = (
            [self._unit_from_record(item) for item in record["units"]]
            if "units" in record
            else self.parser.parse(prompt)
        )
        return TrainingExample(
            example_id=record["id"],
            task=task,
            prompt=prompt,
            units=units,
        )

    def _unit_from_record(self, record: dict) -> InformationUnit:
        return InformationUnit(
            unit_id=record["unit_id"],
            category=record["category"],
            text=record["text"],
            task_utility=float(record["task_utility"]),
            privacy_risk=float(record["privacy_risk"]),
            inference_risk=float(record.get("inference_risk", 0.0)),
        )

