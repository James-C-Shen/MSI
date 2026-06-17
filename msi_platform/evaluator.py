from __future__ import annotations

from collections import Counter

from msi_platform.models import InformationUnit


class Evaluator:
    def metrics(
        self,
        all_units: list[InformationUnit],
        uploaded_units: list[InformationUnit],
        policies: dict[str, str] | None = None,
    ) -> dict[str, float]:
        total = len(all_units)
        uploaded = len(uploaded_units)
        result = {
            "utility": sum(unit.task_utility for unit in uploaded_units),
            "exposure": sum(unit.exposure_cost for unit in uploaded_units),
            "upload_ratio": uploaded / total if total else 0.0,
        }
        if policies:
            counts = Counter(policies.values())
            for action, count in counts.items():
                result[f"policy_{action}"] = float(count)
        return result

