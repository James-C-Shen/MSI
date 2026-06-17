from __future__ import annotations

from msi_platform.models import InformationUnit


class PolicyEngine:
    def assign(
        self,
        all_units: list[InformationUnit],
        uploaded_units: list[InformationUnit],
    ) -> dict[str, str]:
        uploaded_ids = {unit.unit_id for unit in uploaded_units}
        policies: dict[str, str] = {}

        for unit in all_units:
            if unit.unit_id in uploaded_ids:
                policies[unit.unit_id] = "upload"
            elif unit.privacy_risk >= 0.85:
                policies[unit.unit_id] = "local_only"
            elif unit.privacy_risk >= 0.5:
                policies[unit.unit_id] = "abstract"
            else:
                policies[unit.unit_id] = "obfuscate"
        return policies

