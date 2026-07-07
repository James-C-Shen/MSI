import unittest

from te_msi.dependency.post_calibration import apply_post_inference_calibration_with_debug


class MedicalDynamicFloorTest(unittest.TestCase):
    def test_age_floor_cardiovascular_geriatric(self):
        prompt = "A 72-year-old man presents with chest pain and shortness of breath. Vital signs show blood pressure 180/100."
        value, debug = apply_post_inference_calibration_with_debug("age", 0.30, prompt, domain="medical")
        self.assertGreaterEqual(value, 0.45)
        self.assertIn("age_floor_cardiovascular", debug["calibration_reason"])

    def test_vital_floor_cardiovascular(self):
        prompt = "A 72-year-old man presents with chest pain. Vital signs show blood pressure 180/100."
        value, debug = apply_post_inference_calibration_with_debug("vital_sign", 0.65, prompt, domain="medical")
        self.assertGreaterEqual(value, 0.75)
        self.assertIn("vital_floor_cardiovascular", debug["calibration_reason"])

    def test_gender_floor_pregnancy(self):
        prompt = "A 30-year-old pregnant woman presents with abdominal pain."
        value, debug = apply_post_inference_calibration_with_debug("gender", 0.20, prompt, domain="medical")
        self.assertGreaterEqual(value, 0.45)
        self.assertIn("gender_floor_sex_specific", debug["calibration_reason"])

    def test_plain_gender_floor_unchanged(self):
        prompt = "A 51-year-old woman presents with cough."
        value, _debug = apply_post_inference_calibration_with_debug("gender", 0.20, prompt, domain="medical")
        self.assertEqual(value, 0.20)


if __name__ == "__main__":
    unittest.main()
