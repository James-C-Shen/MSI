from __future__ import annotations

import unittest

from te_msi.privacy.privacy_risk import estimate_privacy_risk


class PrivacyRiskEstimatorTests(unittest.TestCase):
    def test_high_risk_identifiers(self) -> None:
        self.assertGreaterEqual(estimate_privacy_risk("person_name", "Rachel Okonkwo"), 0.9)
        self.assertGreaterEqual(estimate_privacy_risk("phone", "07321 654987"), 0.95)
        self.assertGreaterEqual(estimate_privacy_risk("id_doc", "passport AB123"), 0.95)
        self.assertGreaterEqual(estimate_privacy_risk("address", "67 High Street"), 0.9)

    def test_domain_risks(self) -> None:
        self.assertGreaterEqual(estimate_privacy_risk("health_cond", "nut allergy"), 0.85)
        self.assertGreaterEqual(estimate_privacy_risk("budget", "2500"), 0.6)
        self.assertLessEqual(estimate_privacy_risk("task_goal", "book a trip"), 0.2)
        self.assertLessEqual(estimate_privacy_risk("hotel_feature", "free WiFi"), 0.3)


if __name__ == "__main__":
    unittest.main()
