import unittest

from te_msi.router.model_registry import get_domain_config, get_domain_config_by_task_type


class ModelRegistryTest(unittest.TestCase):
    def test_default_checkpoint_paths(self):
        self.assertEqual(get_domain_config("travel").checkpoint_path, "checkpoints/travel/best_model.pt")
        self.assertEqual(get_domain_config("medical").checkpoint_path, "checkpoints/medical/best_model.pt")
        self.assertEqual(get_domain_config("legal").checkpoint_path, "checkpoints/legal/best_model.pt")
        self.assertEqual(get_domain_config("open_dialogue").checkpoint_path, "checkpoints/open_dialogue/best_model.pt")

    def test_task_type_lookup(self):
        self.assertEqual(get_domain_config_by_task_type("travel_planning").domain, "travel")
        self.assertEqual(get_domain_config_by_task_type("medical_diagnosis").domain, "medical")
        self.assertEqual(get_domain_config_by_task_type("legal_holding_selection").domain, "legal")
        self.assertEqual(get_domain_config_by_task_type("open_ended_chat").domain, "open_dialogue")

    def test_unknown_domain_raises_clear_error(self):
        with self.assertRaisesRegex(ValueError, "Unknown domain"):
            get_domain_config("unknown")


if __name__ == "__main__":
    unittest.main()
