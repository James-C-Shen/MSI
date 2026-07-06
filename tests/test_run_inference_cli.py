from __future__ import annotations

import subprocess
import sys
import unittest


class RunInferenceCliTests(unittest.TestCase):
    def test_help_exposes_backbone_path(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/run_inference.py", "--help"],
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("--backbone-path", result.stdout)


if __name__ == "__main__":
    unittest.main()
