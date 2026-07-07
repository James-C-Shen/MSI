from __future__ import annotations

import unittest

from te_msi.dependency.post_calibration import apply_post_inference_calibration


class PostInferenceIdentityCapTests(unittest.TestCase):
    def test_identity_is_capped_for_general_travel(self) -> None:
        prompt = "Hi, my name is Rachel Okonkwo. I want to plan a trip to Belfast."

        self.assertLessEqual(apply_post_inference_calibration("person_name", 0.12, prompt, "travel_planning"), 0.05)
        self.assertLessEqual(apply_post_inference_calibration("phone", 0.20, prompt, "travel_planning"), 0.05)
        self.assertLessEqual(apply_post_inference_calibration("address", 0.20, prompt, "travel_planning"), 0.08)
        self.assertLessEqual(apply_post_inference_calibration("id_doc", 0.20, prompt, "travel_planning"), 0.05)

    def test_identity_required_prompt_is_not_capped(self) -> None:
        prompt = "Please book using my passport 450192837."

        self.assertEqual(apply_post_inference_calibration("id_doc", 0.20, prompt, "travel_planning"), 0.20)

    def test_non_identity_is_not_capped(self) -> None:
        prompt = "Plan a trip to Belfast."

        self.assertEqual(apply_post_inference_calibration("route_destination", 0.20, prompt, "travel_planning"), 0.20)


if __name__ == "__main__":
    unittest.main()
