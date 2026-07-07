import unittest

from te_msi.dependency.category_normalizer import normalize_iu_category


class DomainCategoryNormalizationTest(unittest.TestCase):
    def test_travel_normalization(self):
        self.assertEqual(normalize_iu_category("trip_duration", domain="travel"), "duration")

    def test_medical_normalization(self):
        self.assertEqual(normalize_iu_category("chief_complaint", domain="medical"), "symptom")
        self.assertEqual(normalize_iu_category("sex", domain="medical"), "gender")


if __name__ == "__main__":
    unittest.main()
