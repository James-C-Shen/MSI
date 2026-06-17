from __future__ import annotations

import argparse
import json
from pathlib import Path

from msi_platform.experiment import ExperimentRunner, load_examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MSI exposure-control experiments.")
    parser.add_argument("examples", help="Path to a JSONL examples file.")
    parser.add_argument("--output", help="Optional path for JSON result export.")
    args = parser.parse_args()

    results = ExperimentRunner().run(load_examples(args.examples))
    payload = [result.to_dict() for result in results]

    if args.output:
        Path(args.output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    for result in results:
        metrics = result.metrics
        print(
            f"{result.example_id}\t{result.method}\t"
            f"utility={metrics['utility']:.2f}\t"
            f"exposure={metrics['exposure']:.2f}\t"
            f"upload_ratio={metrics['upload_ratio']:.2f}"
        )


if __name__ == "__main__":
    main()

