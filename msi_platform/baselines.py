from __future__ import annotations

from msi_platform.models import InformationUnit


class FullUploadBaseline:
    name = "full_upload"

    def select(self, units: list[InformationUnit]) -> list[InformationUnit]:
        return list(units)


class SensitiveRedactionBaseline:
    name = "sensitive_redaction"
    sensitive_categories = {"patient_identity", "medical_institution"}

    def select(self, units: list[InformationUnit]) -> list[InformationUnit]:
        return [unit for unit in units if unit.category not in self.sensitive_categories]

