"""Tests for deterministic TE-MSI action transforms."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.candidate_generator import ActionCandidateGenerator
from te_msi.allocation.searcher import BootstrapConstrainedActionSearcher
from te_msi.allocation.transforms import (
    abstract_information_unit,
    obfuscate_information_unit,
    transform_information_unit,
)
from te_msi.pipeline.te_msi_pipeline import TEMSIPipeline


class ActionTransformTests(unittest.TestCase):
    def test_person_name_transform_does_not_leak_raw_name(self) -> None:
        unit = {"raw_content": "John Smith", "semantic_category": "person_name"}

        abstract = abstract_information_unit(unit)
        obfuscate = obfuscate_information_unit(unit)

        for output in (abstract, obfuscate):
            self.assertNotIn("John", output)
            self.assertNotIn("Smith", output)
        self.assertIn("person", obfuscate)
        self.assertIn("masked", obfuscate)

    def test_age_transform(self) -> None:
        unit = {"raw_content": "65-year-old", "semantic_category": "age"}
        self.assertEqual(abstract_information_unit(unit), "an older adult patient")
        self.assertEqual(obfuscate_information_unit(unit), "older adult")

    def test_negated_medical_history_preserves_negation_metadata(self) -> None:
        unit = {
            "raw_content": "no history of pneumonia",
            "semantic_category": "negated_medical_history",
            "negated": True,
        }

        abstract = transform_information_unit(unit, "abstract")
        obfuscate = transform_information_unit(unit, "obfuscate")

        self.assertTrue("no" in abstract.content.lower() or "without" in abstract.content.lower())
        self.assertNotEqual(abstract.content, "pneumonia")
        self.assertEqual(obfuscate.content, "no history of pneumonia")
        self.assertEqual(obfuscate.metadata["strategy"], "preserve_negated_phrase_for_safety")
        self.assertTrue(obfuscate.metadata["preserves_negation"])
        self.assertTrue(obfuscate.metadata["preserves_exact_value"])
        self.assertEqual(obfuscate.metadata["privacy_effect"], "preserve_safety_critical_negation")

    def test_symptom_abstract_and_obfuscate(self) -> None:
        cough = {"raw_content": "cough", "semantic_category": "symptom"}
        fever = {"raw_content": "fever", "semantic_category": "symptom"}
        self.assertEqual(abstract_information_unit(cough), "a respiratory symptom")
        self.assertEqual(obfuscate_information_unit(cough), "cough")
        self.assertEqual(abstract_information_unit(fever), "a constitutional symptom")
        self.assertEqual(obfuscate_information_unit(fever), "fever")

    def test_lab_result_obfuscation(self) -> None:
        self.assertEqual(
            abstract_information_unit({"raw_content": "WBC 15.2", "semantic_category": "lab_result"}),
            "a laboratory result",
        )
        self.assertEqual(
            obfuscate_information_unit({"raw_content": "WBC 15.2", "semantic_category": "lab_result"}),
            "elevated WBC",
        )
        self.assertEqual(
            obfuscate_information_unit({"raw_content": "CRP 85", "semantic_category": "lab_result"}),
            "elevated CRP",
        )

    def test_vital_sign_obfuscation(self) -> None:
        self.assertEqual(
            obfuscate_information_unit({"raw_content": "blood pressure 180/100", "semantic_category": "vital_sign"}),
            "high blood pressure",
        )
        self.assertEqual(
            obfuscate_information_unit({"raw_content": "heart rate 120", "semantic_category": "vital_sign"}),
            "elevated heart rate",
        )

    def test_travel_date_and_budget_transform(self) -> None:
        date_unit = {"raw_content": "2026-07-25", "semantic_category": "travel_date"}
        budget_unit = {"raw_content": "£2500", "semantic_category": "budget"}
        self.assertEqual(abstract_information_unit(date_unit), "a travel date")
        self.assertIn("July 2026", obfuscate_information_unit(date_unit))
        self.assertEqual(abstract_information_unit(budget_unit), "a travel budget constraint")
        self.assertEqual(obfuscate_information_unit(budget_unit), "budget range: 2000-3000")

    def test_candidate_metadata_records_transform(self) -> None:
        unit = {
            "id": "I1",
            "raw_content": "65-year-old",
            "semantic_category": "age",
            "privacy_risk": 0.45,
            "task_dependency": 0.45,
        }

        candidates = ActionCandidateGenerator().generate_for_unit(unit, {"task_type": "medical_diagnosis"})
        by_action = {candidate.action: candidate for candidate in candidates}

        self.assertEqual(by_action[InformationAction.ABSTRACT].metadata["transform"]["transform_type"], "abstract")
        self.assertEqual(by_action[InformationAction.OBFUSCATE].metadata["transform"]["transform_type"], "obfuscate")
        self.assertEqual(by_action[InformationAction.LOCAL].metadata["transform"]["transform_type"], "local")
        self.assertEqual(by_action[InformationAction.RETAIN].metadata["transform"]["transform_type"], "retain")

    def test_negated_history_obfuscate_candidate_preserves_phrase(self) -> None:
        unit = {
            "id": "I4",
            "raw_content": "no history of pneumonia",
            "semantic_category": "negated_medical_history",
            "privacy_risk": 0.60,
            "task_dependency": 0.50,
            "negated": True,
        }

        candidates = ActionCandidateGenerator().generate_for_unit(unit, {"task_type": "medical_diagnosis"})
        by_action = {candidate.action: candidate for candidate in candidates}
        obfuscate = by_action[InformationAction.OBFUSCATE]

        self.assertEqual(obfuscate.transformed_content, "no history of pneumonia")
        self.assertTrue(obfuscate.visible_to_cloud)
        self.assertTrue(obfuscate.metadata["transform"]["preserves_negation"])
        self.assertEqual(obfuscate.metadata["transform"]["strategy"], "preserve_negated_phrase_for_safety")

    def test_selected_candidate_metadata_is_copied_to_allocation(self) -> None:
        unit = {
            "id": "I2",
            "raw_content": "65-year-old",
            "semantic_category": "age",
            "privacy_risk": 0.45,
            "task_dependency": 0.45,
        }
        candidates = ActionCandidateGenerator().generate([unit], {"task_type": "medical_diagnosis"})

        allocated = BootstrapConstrainedActionSearcher()._allocate_unit(unit, candidates)

        self.assertEqual(allocated.action, InformationAction.OBFUSCATE)
        self.assertEqual(allocated.transformed_content, "older adult")
        self.assertEqual(allocated.metadata["transform"]["strategy"], "age_bucket")

    def test_searcher_fallback_still_uses_transform_metadata(self) -> None:
        unit = {
            "id": "I3",
            "raw_content": "no history of pneumonia",
            "semantic_category": "negated_medical_history",
            "privacy_risk": 0.60,
            "task_dependency": 0.50,
        }

        allocated = BootstrapConstrainedActionSearcher()._allocate_unit(unit, {})

        self.assertEqual(allocated.action, InformationAction.OBFUSCATE)
        self.assertEqual(allocated.transformed_content, "no history of pneumonia")
        self.assertTrue(allocated.visible_to_cloud)
        self.assertEqual(allocated.metadata["transform"]["transform_type"], "obfuscate")
        self.assertTrue(allocated.metadata["transform"]["preserves_negation"])

    def test_dry_run_pipeline_preserves_existing_medical_visibility(self) -> None:
        parsed = {
            "task": {
                "task_id": "inf-001",
                "task_type": "medical_diagnosis",
                "instruction": "What is the likely diagnosis?",
                "domain": "medical",
                "utility_threshold": 0.8,
                "metadata": {},
            },
            "prompt": "My name is John Smith. A 65-year-old man with no history of pneumonia presents with cough and fever. What is the likely diagnosis?",
            "information_units": [
                {"id": "I1", "raw_content": "John Smith", "span": [11, 21], "semantic_category": "person_name", "privacy_risk": 0.95, "task_dependency": 0.01, "dependency": 0.01},
                {"id": "I2", "raw_content": "65-year-old", "span": [25, 36], "semantic_category": "age", "privacy_risk": 0.45, "task_dependency": 0.45, "dependency": 0.45},
                {"id": "I4", "raw_content": "no history of pneumonia", "span": [46, 69], "semantic_category": "negated_medical_history", "privacy_risk": 0.6, "task_dependency": 0.5, "dependency": 0.5, "negated": True},
                {"id": "I5", "raw_content": "cough", "span": [84, 89], "semantic_category": "symptom", "privacy_risk": 0.85, "task_dependency": 0.75, "dependency": 0.75},
                {"id": "I7", "raw_content": "What is the likely diagnosis?", "span": [101, 130], "semantic_category": "task_goal", "privacy_risk": 0.1, "task_dependency": 0.71, "dependency": 0.71},
            ],
        }
        pipeline = TEMSIPipeline(
            checkpoint_dir="checkpoints",
            backbone_path="/home/shenchenxi/models/all-MiniLM-L6-v2",
            cloud_model_path="/home/shenchenxi/models/Meta-Llama-3-8B-Instruct",
            local_model_path="/home/shenchenxi/models/Qwen2.5-7B-Instruct",
            device="cpu",
            dry_run=True,
        )

        with patch("te_msi.pipeline.te_msi_pipeline.parse_prompt_with_existing_pipeline", return_value=parsed):
            result = pipeline.run(parsed["prompt"], "medical_diagnosis", "What is the likely diagnosis?").to_dict()

        self.assertNotIn("John Smith", result["minimal_cloud_request"])
        self.assertIn("no history of pneumonia", result["minimal_cloud_request"])
        allocated = {unit["unit_id"]: unit for unit in result["allocation_policy"]["allocated_units"]}
        self.assertEqual(allocated["I2"]["transformed_content"], "older adult")
        self.assertEqual(allocated["I2"]["metadata"]["transform"]["strategy"], "age_bucket")
        self.assertTrue(allocated["I4"]["metadata"]["transform"]["preserves_negation"])
        self.assertEqual(result["cloud_response"], "[DRY_RUN] Cloud inference skipped.")
        self.assertEqual(result["final_response"], "[DRY_RUN] Local refinement skipped.")
        self.assertTrue(result["metadata"]["threat_model"]["local_trusted"])
        self.assertTrue(result["metadata"]["threat_model"]["final_response_may_use_local_private_info"])


if __name__ == "__main__":
    unittest.main()
