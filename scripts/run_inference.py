from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi import Task, build_default_runner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TE-MSI Milestone 1 rule-based inference.")
    parser.add_argument("--config", default="configs/debug.yaml", help="Reserved config path for later milestones.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--task-type", default="medical_recommendation")
    parser.add_argument("--task-id", default="demo_001")
    parser.add_argument("--instruction", default="generate treatment advice")
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()

    task = Task(
        task_id=args.task_id,
        task_type=args.task_type,
        instruction=args.instruction,
        utility_threshold=args.threshold,
    )
    result = build_default_runner().run(args.prompt, task)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

