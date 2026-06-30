from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi import Task, build_default_runner, build_runner
from te_msi.parser.ner_llm_parser import DEFAULT_LOCAL_MODEL_PATH, NERLLMInformationParser, TransformersLLMClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TE-MSI Milestone 1 rule-based inference.")
    parser.add_argument("--config", default="configs/debug.yaml", help="Reserved config path for later milestones.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--task-type", default="medical_recommendation")
    parser.add_argument("--task-id", default="demo_001")
    parser.add_argument("--instruction", default="generate treatment advice")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--parser", choices=["rule", "ner_llm"], default="rule")
    parser.add_argument("--llm-model-path", default=DEFAULT_LOCAL_MODEL_PATH)
    args = parser.parse_args()

    task = Task(
        task_id=args.task_id,
        task_type=args.task_type,
        instruction=args.instruction,
        utility_threshold=args.threshold,
    )
    runner = build_default_runner()
    if args.parser == "ner_llm":
        runner = build_runner(
            parser=NERLLMInformationParser(
                llm_client=TransformersLLMClient(model_path=args.llm_model_path)
            )
        )
    result = runner.run(args.prompt, task)
    print(json.dumps(result.to_dict(), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
