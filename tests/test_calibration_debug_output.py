import unittest

from scripts.run_inference import serialize_inference_unit, set_dependency_score
from te_msi.dependency.post_calibration import apply_post_inference_calibration_with_debug
from te_msi.schemas import InformationUnit


class CalibrationDebugOutputTest(unittest.TestCase):
    def test_symptom_floor_debug(self):
        value, debug = apply_post_inference_calibration_with_debug("symptom", 0.50, "A patient has cough.", domain="medical")
        self.assertEqual(value, 0.70)
        self.assertEqual(debug["floor_applied"], 0.70)

    def test_identity_cap_debug(self):
        value, debug = apply_post_inference_calibration_with_debug("person_name", 0.20, "My name is John Smith.", domain="medical")
        self.assertLessEqual(value, 0.05)
        self.assertEqual(debug["cap_applied"], 0.05)

    def test_no_floor_when_raw_is_high(self):
        value, debug = apply_post_inference_calibration_with_debug("symptom", 0.90, "A patient has cough.", domain="medical")
        self.assertEqual(value, 0.90)
        self.assertIsNone(debug["floor_applied"])

    def test_serialize_includes_calibration_only_when_requested(self):
        unit = InformationUnit("I1", "cough", "symptom")
        set_dependency_score(unit, 0.50)
        payload = serialize_inference_unit(unit, 0.1, "A patient has cough.", domain="medical", include_calibration_debug=True)
        self.assertIn("calibration", payload)
        self.assertEqual(payload["dependency"], payload["calibration"]["calibrated_dependency"])

        unit2 = InformationUnit("I2", "cough", "symptom")
        set_dependency_score(unit2, 0.50)
        payload2 = serialize_inference_unit(unit2, 0.1, "A patient has cough.", domain="medical")
        self.assertNotIn("calibration", payload2)


if __name__ == "__main__":
    unittest.main()
