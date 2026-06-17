from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from msi_platform.baselines import FullUploadBaseline, SensitiveRedactionBaseline
from msi_platform.evaluator import Evaluator
from msi_platform.models import ExperimentResult, TaskSpec
from msi_platform.parser import RuleBasedPromptParser
from msi_platform.policy import PolicyEngine
from msi_platform.selector import GreedyMSISelector


def load_examples(path: str | Path) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                examples.append(json.loads(stripped))
    return examples


class ExperimentRunner:
    def __init__(self) -> None:
        self.parser = RuleBasedPromptParser()
        self.selector = GreedyMSISelector()
        self.policy = PolicyEngine()
        self.evaluator = Evaluator()
        self.baselines = [FullUploadBaseline(), SensitiveRedactionBaseline()]

    def run(self, examples: Iterable[dict[str, Any]]) -> list[ExperimentResult]:
        results: list[ExperimentResult] = []
        for example in examples:
            task = TaskSpec(
                name=example["task"],
                description=example.get("description", example["task"]),
                utility_threshold=float(example.get("utility_threshold", 0.75)),
            )
            units = self.parser.parse(example["prompt"])

            for baseline in self.baselines:
                uploaded = baseline.select(units)
                policies = self.policy.assign(units, uploaded)
                results.append(
                    ExperimentResult(
                        example_id=example["id"],
                        task=task,
                        method=baseline.name,
                        uploaded_units=uploaded,
                        policies=policies,
                        metrics=self.evaluator.metrics(units, uploaded, policies),
                    )
                )

            uploaded = self.selector.select(task, units)
            policies = self.policy.assign(units, uploaded)
            results.append(
                ExperimentResult(
                    example_id=example["id"],
                    task=task,
                    method="msi",
                    uploaded_units=uploaded,
                    policies=policies,
                    metrics=self.evaluator.metrics(units, uploaded, policies),
                )
            )
        return results

