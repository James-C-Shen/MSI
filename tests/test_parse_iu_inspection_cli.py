from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_parse_iu_prompt_file_outputs_detailed_span_audit(tmp_path: Path) -> None:
    prompt = "Alice visited Beijing on July 15, 2026 and needs travel advice."
    prompt_file = tmp_path / "prompt.txt"
    output_file = tmp_path / "ius.json"
    prompt_file.write_text(prompt, encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            "scripts/parse_iu.py",
            "--prompt-file",
            str(prompt_file),
            "--output",
            str(output_file),
            "--parser",
            "fast",
            "--disable-gliner",
            "--disable-llm",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(output_file.read_text(encoding="utf-8"))
    assert payload["summary"]["prompt_characters"] == len(prompt)
    assert payload["summary"]["information_unit_count"] == len(payload["information_units"])
    assert payload["information_units"]
    for unit in payload["information_units"]:
        assert "metadata" in unit
        assert "span_matches_raw" in unit
        if unit["span"] is not None:
            start, end = unit["span"]
            assert unit["span_text"] == prompt[start:end]
