import unittest

from te_msi.privacy.privacy_risk import estimate_privacy_risk


class DomainPrivacyRiskTest(unittest.TestCase):
    def test_medical_profile(self):
        self.assertGreaterEqual(estimate_privacy_risk("symptom", "cough", domain="medical"), 0.80)
        self.assertGreaterEqual(estimate_privacy_risk("person_name", "John Smith", domain="medical"), 0.90)

    def test_travel_profile(self):
        self.assertLessEqual(estimate_privacy_risk("hotel_feature", "free WiFi", domain="travel"), 0.30)
        self.assertGreaterEqual(estimate_privacy_risk("person_name", "Rachel Okonkwo", domain="travel"), 0.90)


if __name__ == "__main__":
    unittest.main()
