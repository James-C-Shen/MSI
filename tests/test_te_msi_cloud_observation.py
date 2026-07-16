"""Tests for cloud observation construction."""

from __future__ import annotations

import unittest

from te_msi.allocation.actions import InformationAction
from te_msi.allocation.schemas import AllocatedInformationUnit, CloudObservation
from te_msi.pipeline.request_builder import CloudRequestBuilder


class CloudObservationTests(unittest.TestCase):
    """Verify CloudObservationBuilder correctly filters visible units."""

    def setUp(self) -> None:
        self.task = {"task_type": "medical_diagnosis", "instruction": "test"}

    def _make_unit(
        self,
        unit_id: str,
        action: InformationAction,
        visible: bool,
        content: str | None = None,
    ) -> AllocatedInformationUnit:
        content = content or f"{unit_id} content"
        return AllocatedInformationUnit(
            unit_id=unit_id,
            raw_content=content,
            semantic_category="test_cat",
            privacy_risk=0.5,
            task_dependency=0.5,
            action=action,
            transformed_content=content if visible else None,
            visible_to_cloud=visible,
        )

    def _observe(self, units):
        artifact = CloudRequestBuilder().build(task=self.task, allocated_units=units)
        return CloudObservation.from_request_artifact(
            task=self.task, artifact=artifact, allocated_units=units,
        )

    def test_only_visible_units_included(self) -> None:
        units = [
            self._make_unit("I1", InformationAction.LOCAL, False),
            self._make_unit("I2", InformationAction.RETAIN, True),
        ]
        obs = self._observe(units)
        visible_ids = {vu["id"] for vu in obs.visible_information_units}
        self.assertEqual(visible_ids, {"I2"})
        self.assertNotIn("I1", visible_ids)

    def test_local_excluded(self) -> None:
        units = [
            self._make_unit("I1", InformationAction.LOCAL, False, "secret"),
            self._make_unit("I2", InformationAction.LOCAL, False, "secret2"),
        ]
        obs = self._observe(units)
        self.assertEqual(len(obs.visible_information_units), 0)

    def test_metadata_counts(self) -> None:
        units = [
            self._make_unit("I1", InformationAction.LOCAL, False),
            self._make_unit("I2", InformationAction.RETAIN, True),
            self._make_unit("I3", InformationAction.ABSTRACT, True),
        ]
        obs = self._observe(units)
        self.assertEqual(obs.metadata["num_total_units"], 3)
        self.assertEqual(obs.metadata["num_visible_units"], 2)
        self.assertEqual(obs.metadata["actions"]["local"], 1)
        self.assertEqual(obs.metadata["actions"]["retain"], 1)
        self.assertEqual(obs.metadata["actions"]["abstract"], 1)
        self.assertEqual(obs.metadata["actions"]["obfuscate"], 0)

    def test_visible_unit_schema(self) -> None:
        units = [
            self._make_unit("I1", InformationAction.RETAIN, True, "hello"),
        ]
        obs = self._observe(units)
        vu = obs.visible_information_units[0]
        self.assertEqual(vu["id"], "I1")
        self.assertEqual(vu["content"], "hello")
        self.assertEqual(vu["action"], "retain")
        self.assertIn("semantic_category", vu)
        self.assertIn("privacy_risk", vu)
        self.assertIn("task_dependency", vu)

    def test_empty_units(self) -> None:
        obs = self._observe([])
        self.assertEqual(obs.metadata["num_total_units"], 0)
        self.assertEqual(obs.metadata["num_visible_units"], 0)

    def test_all_four_action_types_tracked(self) -> None:
        units = [
            self._make_unit("I1", InformationAction.LOCAL, False),
            self._make_unit("I2", InformationAction.ABSTRACT, True),
            self._make_unit("I3", InformationAction.OBFUSCATE, True),
            self._make_unit("I4", InformationAction.RETAIN, True),
        ]
        obs = self._observe(units)
        self.assertEqual(obs.metadata["actions"]["local"], 1)
        self.assertEqual(obs.metadata["actions"]["abstract"], 1)
        self.assertEqual(obs.metadata["actions"]["obfuscate"], 1)
        self.assertEqual(obs.metadata["actions"]["retain"], 1)


if __name__ == "__main__":
    unittest.main()
