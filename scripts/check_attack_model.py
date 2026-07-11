#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from te_msi.audit.logprob_scorer import CandidateLogProbScorer


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a local Audit-TIE causal LM attacker")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--json-out")
    args = parser.parse_args()
    scorer = CandidateLogProbScorer(args.model_path, args.device, args.dtype, args.batch_size)
    scores = scorer.score_candidates(
        "Domain: medical\nTarget category: age\nThe hidden value is:",
        ["45-year-old", "65-year-old", "85-year-old"],
        "65-year-old",
    )
    probability_sum = sum(score.probability for score in scores)
    result = {
        "scores": [score.to_dict() for score in scores],
        "probability_sum": probability_sum,
        "probability_sum_valid": abs(probability_sum - 1.0) <= 1e-5,
        "diagnostics": scorer.diagnostics(),
        "generate_called": False,
    }
    output = json.dumps(result, ensure_ascii=False, indent=2)
    print(output)
    if args.json_out:
        output_path = Path(args.json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output, encoding="utf-8")
    if not result["probability_sum_valid"] or scorer.model_load_count != 1:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
