from __future__ import annotations

from te_msi.schemas import Action, CloudObservation, InformationUnit, Policy, Task


class LocalMockCloudLLM:
    def generate(self, task: Task, observation: CloudObservation) -> str:
        if task.task_type == "medical_recommendation":
            return f"Mock treatment advice based on: {observation.text}"
        return f"Mock response based on: {observation.text}"


class LocalMockFusion:
    def fuse(self, task: Task, units: list[InformationUnit], policy: Policy, cloud_output: str) -> str:
        local_count = sum(1 for action in policy.actions.values() if action == Action.LOCAL)
        return f"{cloud_output} [local_units_retained={local_count}]"

