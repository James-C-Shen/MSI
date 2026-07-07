import unittest

from te_msi.privacy.privacy_risk import estimate_privacy_risk


class MedicalPrivacyRiskTest(unittest.TestCase):
    def test_medical_risk_priors_with_task_type(self):
        self.assertGreaterEqual(
            estimate_privacy_risk("symptom", "cough", task_type="medical_diagnosis"),
            0.8,
        )
        self.assertGreaterEqual(
            estimate_privacy_risk("lab_result", "CRP=38", task_type="medical_diagnosis"),
            0.85,
        )
        self.assertGreaterEqual(
            estimate_privacy_risk("diagnosis", "pneumonia", task_type="medical_diagnosis"),
            0.9,
        )
        self.assertLessEqual(
            estimate_privacy_risk("task_goal", "What is the likely diagnosis?", task_type="medical_diagnosis"),
            0.2,
        )

    def test_travel_duration_prior_is_unchanged_without_medical_task(self):
        self.assertLessEqual(estimate_privacy_risk("duration", "7 days", task_type="travel_planning"), 0.3)


if __name__ == "__main__":
    unittest.main()
